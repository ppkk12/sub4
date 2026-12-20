#include "vk/vk_context.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace sub4::vk {

namespace {
constexpr uint64_t MiB = 1ull << 20;

std::string vkerr(const char* what, VkResult r) { return std::string(what) + " failed: VkResult " + std::to_string(r); }

bool has_ext(const std::vector<VkExtensionProperties>& v, const char* name) {
  for (auto& e : v)
    if (std::strcmp(e.extensionName, name) == 0) return true;
  return false;
}
}  // namespace

Context::~Context() {
  if (dev_) {
    vkDeviceWaitIdle(dev_);
    if (fence_) vkDestroyFence(dev_, fence_, nullptr);
    if (pool_) vkDestroyCommandPool(dev_, pool_, nullptr);
    vkDestroyDevice(dev_, nullptr);
  }
  if (inst_) vkDestroyInstance(inst_, nullptr);
}

bool Context::init(const ContextOptions& opt, std::string* err) {
  opt_ = opt;
  if (!load_vulkan_library()) {
    if (err) *err = "vulkan-1.dll not available";
    return false;
  }
  uint32_t api = VK_API_VERSION_1_0;
  if (vkEnumerateInstanceVersion) vkEnumerateInstanceVersion(&api);
  if (api < VK_API_VERSION_1_3) {
    if (err) *err = "Vulkan 1.3 loader required";
    return false;
  }
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "sub4";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  VkResult r = vkCreateInstance(&ici, nullptr, &inst_);
  if (r != VK_SUCCESS) {
    if (err) *err = vkerr("vkCreateInstance", r);
    return false;
  }
  load_instance_functions(inst_);

  uint32_t n = 0;
  vkEnumeratePhysicalDevices(inst_, &n, nullptr);
  std::vector<VkPhysicalDevice> devs(n);
  vkEnumeratePhysicalDevices(inst_, &n, devs.data());
  int best = -1, best_score = -1;
  for (uint32_t i = 0; i < n; ++i) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(devs[i], &p);
    if (p.apiVersion < VK_API_VERSION_1_3) continue;
    int s = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
    if (opt.device_index == static_cast<int>(i)) s = 100;
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && opt.device_index != static_cast<int>(i)) continue;
    if (s > best_score) { best = static_cast<int>(i); best_score = s; }
  }
  if (best < 0) {
    if (err) *err = "no Vulkan 1.3 GPU found";
    return false;
  }
  phys_ = devs[best];
  vkGetPhysicalDeviceProperties(phys_, &props_);
  vkGetPhysicalDeviceMemoryProperties(phys_, &mem_);

  uint32_t ne = 0;
  vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> exts(ne);
  vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, exts.data());
  if (!has_ext(exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
    if (err) *err = "VK_EXT_memory_budget is required (VRAM budget must be observable)";
    return false;
  }
  if (opt_.scale_to_device && !integrated())
    for (const HeapBudget& h : heap_budgets())
      if (h.device_local && h.budget > 512 * MiB) opt_.vram_limit = std::max(opt_.vram_limit, h.budget - 512 * MiB);

  VkPhysicalDeviceSubgroupSizeControlProperties sgc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
  VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  sg.pNext = &sgc;
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  p2.pNext = &sg;
  vkGetPhysicalDeviceProperties2(phys_, &p2);
  subgroup_size_ = sg.subgroupSize;
  min_subgroup_ = sgc.minSubgroupSize ? sgc.minSubgroupSize : sg.subgroupSize;
  max_subgroup_ = sgc.maxSubgroupSize ? sgc.maxSubgroupSize : sg.subgroupSize;
  const bool sg_arith = (sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) &&
                        (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT);
  if (!sg_arith) {
    if (err) *err = "subgroup arithmetic in compute shaders is required";
    return false;
  }

  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  f2.pNext = &f13;
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  f13.pNext = &f12;
  vkGetPhysicalDeviceFeatures2(phys_, &f2);
  if (!f12.timelineSemaphore) {
    if (err) *err = "timeline semaphores are required";
    return false;
  }
  sg_control_ = f13.subgroupSizeControl && (sgc.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
  full_subgroups_ = f13.computeFullSubgroups;

  // Queues: a compute queue, and a dedicated transfer-only family if the device has one (Ping-Pong DMA).
  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(phys_, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qf(nq);
  vkGetPhysicalDeviceQueueFamilyProperties(phys_, &nq, qf.data());
  compute_family_ = UINT32_MAX;
  transfer_family_ = UINT32_MAX;
  for (uint32_t i = 0; i < nq; ++i) {
    if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && compute_family_ == UINT32_MAX) compute_family_ = i;
    if ((qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qf[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) &&
        transfer_family_ == UINT32_MAX)
      transfer_family_ = i;
  }
  if (compute_family_ == UINT32_MAX) {
    if (err) *err = "no compute queue";
    return false;
  }
  if (transfer_family_ == UINT32_MAX) transfer_family_ = compute_family_;
  ts_valid_bits_ = qf[compute_family_].timestampValidBits;

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci[2]{};
  uint32_t nqci = 0;
  for (uint32_t fam : {compute_family_, transfer_family_}) {
    if (nqci == 1 && fam == compute_family_) break;
    qci[nqci] = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci[nqci].queueFamilyIndex = fam;
    qci[nqci].queueCount = 1;
    qci[nqci].pQueuePriorities = &prio;
    ++nqci;
  }
  VkPhysicalDeviceVulkan13Features en13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  en13.subgroupSizeControl = sg_control_ ? VK_TRUE : VK_FALSE;
  en13.computeFullSubgroups = full_subgroups_ ? VK_TRUE : VK_FALSE;
  en13.synchronization2 = f13.synchronization2;
  VkPhysicalDeviceVulkan12Features en12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  en12.timelineSemaphore = VK_TRUE;
  en13.pNext = &en12;
  const char* dev_exts[] = {VK_EXT_MEMORY_BUDGET_EXTENSION_NAME};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &en13;
  dci.queueCreateInfoCount = nqci;
  dci.pQueueCreateInfos = qci;
  dci.enabledExtensionCount = 1;
  dci.ppEnabledExtensionNames = dev_exts;
  r = vkCreateDevice(phys_, &dci, nullptr, &dev_);
  if (r != VK_SUCCESS) {
    if (err) *err = vkerr("vkCreateDevice", r);
    return false;
  }
  load_device_functions(dev_);
  vkGetDeviceQueue(dev_, compute_family_, 0, &compute_q_);
  vkGetDeviceQueue(dev_, transfer_family_, 0, &transfer_q_);

  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pci.queueFamilyIndex = compute_family_;
  vkCreateCommandPool(dev_, &pci, nullptr, &pool_);
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  vkCreateFence(dev_, &fci, nullptr, &fence_);
  return true;
}

std::vector<HeapBudget> Context::heap_budgets() const {
  VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 m2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
  m2.pNext = &b;
  vkGetPhysicalDeviceMemoryProperties2(phys_, &m2);
  std::vector<HeapBudget> v(m2.memoryProperties.memoryHeapCount);
  for (uint32_t i = 0; i < v.size(); ++i) {
    v[i].size = m2.memoryProperties.memoryHeaps[i].size;
    v[i].budget = b.heapBudget[i];
    v[i].usage = b.heapUsage[i];
    if (opt_.os_budget_for_test) v[i].budget = opt_.os_budget_for_test;
    v[i].device_local = (m2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
  }
  return v;
}

void Context::warn_os_budget(const std::string& why) const {
  if (os_budget_warned_) return;
  os_budget_warned_ = true;
  std::fprintf(stderr, "WARNING: Windows lowered the GPU memory share of this program (%s), usually because other "
                       "programs need it. Sub4 goes on, but may get slower.\n", why.c_str());
}

void Context::assert_vram_budget(const char* where) const {
  bool bad = vram_used_ > opt_.vram_limit;
  std::string why = "Sub4 allocations " + std::to_string(vram_used_ / MiB) + " MiB, limit " + std::to_string(opt_.vram_limit / MiB) + " MiB";
  for (const auto& h : heap_budgets())
    if (h.device_local && h.usage > h.budget) {
      const std::string over = "heap usage " + std::to_string(h.usage / MiB) + " MiB > OS budget " + std::to_string(h.budget / MiB) + " MiB";
      why += "; " + over;
      if (integrated()) warn_os_budget(over);
      else bad = true;
    }
  if (!bad) return;
  std::fprintf(stderr, "FATAL VRAM budget violation at %s: %s\n", where, why.c_str());
  std::abort();
}

void Context::print_summary() const {
  static const char* types[] = {"other", "integrated", "discrete", "virtual", "cpu"};
  std::printf("device: %s (%s), Vulkan %u.%u.%u\n", props_.deviceName,
              props_.deviceType <= 4 ? types[props_.deviceType] : "?", VK_API_VERSION_MAJOR(props_.apiVersion),
              VK_API_VERSION_MINOR(props_.apiVersion), VK_API_VERSION_PATCH(props_.apiVersion));
  std::printf("  subgroup: default %u, range [%u, %u], size control %s, full subgroups %s\n", subgroup_size_,
              min_subgroup_, max_subgroup_, sg_control_ ? "yes" : "no", full_subgroups_ ? "yes" : "no");
  std::printf("  queues: compute family %u, transfer family %u (%s)\n", compute_family_, transfer_family_,
              has_dedicated_transfer() ? "dedicated DMA queue" : "shared with compute");
  auto hb = heap_budgets();
  for (size_t i = 0; i < hb.size(); ++i)
    std::printf("  heap %zu: %s size %.0f MiB, budget %.0f MiB, usage %.0f MiB\n", i,
                hb[i].device_local ? "DEVICE_LOCAL" : "host        ", hb[i].size / double(MiB),
                hb[i].budget / double(MiB), hb[i].usage / double(MiB));
  std::printf("  Sub4 VRAM limit %.0f MiB\n", opt_.vram_limit / double(MiB));
  if (integrated())
    std::printf("  NOTE: integrated GPU - DEVICE_LOCAL memory is carved out of system RAM, so the VRAM\n"
                "        budget is also charged against the 8GB-PC RAM budget.\n");
}

int Context::find_type(uint32_t bits, VkMemoryPropertyFlags need, VkMemoryPropertyFlags avoid, bool want_device_heap) const {
  for (int pass = 0; pass < 2; ++pass) {
    for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i) {
      if (!(bits & (1u << i))) continue;
      const auto f = mem_.memoryTypes[i].propertyFlags;
      if ((f & need) != need) continue;
      if (pass == 0 && (f & avoid)) continue;
      const bool dev_heap = mem_.memoryHeaps[mem_.memoryTypes[i].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
      if (want_device_heap && !dev_heap) continue;
      return static_cast<int>(i);
    }
  }
  return -1;
}

bool Context::check_budget(uint32_t heap, VkDeviceSize size, std::string* err) const {
  const bool dev_heap = mem_.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
  if (!dev_heap) return true;
  std::string why;
  if (vram_used_ + size > opt_.vram_limit) {
    why = "Sub4 VRAM limit: used " + std::to_string(vram_used_ / MiB) + " MiB + request " +
          std::to_string(size / MiB) + " MiB > " + std::to_string(opt_.vram_limit / MiB) + " MiB";
  } else {
    auto hb = heap_budgets();
    if (hb[heap].usage + size > hb[heap].budget) {
      const std::string over = "heap usage " + std::to_string(hb[heap].usage / MiB) + " MiB + request " +
                               std::to_string(size / MiB) + " MiB > OS budget " + std::to_string(hb[heap].budget / MiB) + " MiB";
      if (integrated()) warn_os_budget(over);
      else why = "VK_EXT_memory_budget: " + over + " (would spill to shared memory)";
    }
  }
  if (why.empty()) return true;
  if (opt_.abort_on_budget_violation) {
    std::fprintf(stderr, "FATAL VRAM budget violation: %s\n", why.c_str());
    std::abort();
  }
  if (err) *err = why;
  return false;
}

bool Context::alloc(VkDeviceSize size, VkBufferUsageFlags usage, Placement where, Buffer& out, std::string* err) {
  out = Buffer{};
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = size;
  bci.usage = usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  const uint32_t fams[2] = {compute_family_, transfer_family_};
  if (has_dedicated_transfer()) {  // weights are written by the DMA queue and read by the compute queue
    bci.sharingMode = VK_SHARING_MODE_CONCURRENT;
    bci.queueFamilyIndexCount = 2;
    bci.pQueueFamilyIndices = fams;
  }
  VkResult r = vkCreateBuffer(dev_, &bci, nullptr, &out.buf);
  if (r != VK_SUCCESS) {
    if (err) *err = vkerr("vkCreateBuffer", r);
    return false;
  }
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(dev_, out.buf, &req);
  int type = where == Placement::DeviceLocal
                 ? find_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, true)
                 : find_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
  if (where == Placement::HostReadback) {
    const int cached = find_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                 VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
    if (cached >= 0) type = cached;
  }
  if (type < 0) {
    vkDestroyBuffer(dev_, out.buf, nullptr);
    out.buf = VK_NULL_HANDLE;
    if (err) *err = "no suitable memory type (DEVICE_LOCAL requests never fall back to host memory)";
    return false;
  }
  const uint32_t heap = mem_.memoryTypes[type].heapIndex;
  if (!check_budget(heap, req.size, err)) {
    vkDestroyBuffer(dev_, out.buf, nullptr);
    out.buf = VK_NULL_HANDLE;
    return false;
  }
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = static_cast<uint32_t>(type);
  r = vkAllocateMemory(dev_, &mai, nullptr, &out.mem);
  if (r != VK_SUCCESS) {
    vkDestroyBuffer(dev_, out.buf, nullptr);
    out.buf = VK_NULL_HANDLE;
    if (err) *err = vkerr("vkAllocateMemory", r);
    return false;
  }
  vkBindBufferMemory(dev_, out.buf, out.mem, 0);
  out.size = size;
  out.alloc_size = req.size;
  out.counted = (mem_.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
  if (out.counted) {
    vram_used_ += req.size;
    if (vram_used_ > vram_peak_) vram_peak_ = vram_used_;
  }
  if (mem_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
    vkMapMemory(dev_, out.mem, 0, VK_WHOLE_SIZE, 0, &out.mapped);
  return true;
}

void Context::free(Buffer& b) {
  if (b.mapped) vkUnmapMemory(dev_, b.mem);
  if (b.buf) vkDestroyBuffer(dev_, b.buf, nullptr);
  if (b.mem) vkFreeMemory(dev_, b.mem, nullptr);
  if (b.counted) vram_used_ -= b.alloc_size;
  b = Buffer{};
}

bool Context::run(const std::function<void(VkCommandBuffer)>& rec, std::string* err) {
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = pool_;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  VkCommandBuffer cb;
  vkAllocateCommandBuffers(dev_, &cai, &cb);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cb, &bi);
  rec(cb);
  vkEndCommandBuffer(cb);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cb;
  vkResetFences(dev_, 1, &fence_);
  VkResult r = vkQueueSubmit(compute_q_, 1, &si, fence_);
  if (r == VK_SUCCESS) r = vkWaitForFences(dev_, 1, &fence_, VK_TRUE, 60ull * 1000 * 1000 * 1000);
  vkFreeCommandBuffers(dev_, pool_, 1, &cb);
  if (r != VK_SUCCESS) {
    if (err) *err = vkerr("vkQueueSubmit/vkWaitForFences", r);
    return false;
  }
  return true;
}

bool Context::upload(Buffer& dst, const void* src, size_t bytes, std::string* err) {
  Buffer st;
  if (!alloc(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Placement::HostStaging, st, err)) return false;
  std::memcpy(st.mapped, src, bytes);
  bool ok = run([&](VkCommandBuffer cb) {
    VkBufferCopy c{0, 0, bytes};
    vkCmdCopyBuffer(cb, st.buf, dst.buf, 1, &c);
  }, err);
  free(st);
  return ok;
}

bool Context::download(Buffer& src, void* dst, size_t bytes, std::string* err) {
  Buffer st;
  if (!alloc(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Placement::HostStaging, st, err)) return false;
  bool ok = run([&](VkCommandBuffer cb) {
    VkBufferCopy c{0, 0, bytes};
    vkCmdCopyBuffer(cb, src.buf, st.buf, 1, &c);
  }, err);
  if (ok) std::memcpy(dst, st.mapped, bytes);
  free(st);
  return ok;
}

bool Context::create_pipeline(const uint32_t* spirv, size_t spirv_bytes, uint32_t n_buffers, uint32_t push_bytes,
                              uint32_t local_size_x, uint32_t required_subgroup, Pipeline& out, std::string* err,
                              uint32_t spec_id1) {
  out = Pipeline{};
  out.n_buffers = n_buffers;
  out.push_bytes = push_bytes;
  std::vector<VkDescriptorSetLayoutBinding> b(n_buffers);
  for (uint32_t i = 0; i < n_buffers; ++i)
    b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dl.bindingCount = n_buffers;
  dl.pBindings = b.data();
  vkCreateDescriptorSetLayout(dev_, &dl, nullptr, &out.dsl);
  VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &out.dsl;
  pl.pushConstantRangeCount = push_bytes ? 1 : 0;
  pl.pPushConstantRanges = &pr;
  vkCreatePipelineLayout(dev_, &pl, nullptr, &out.layout);

  VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smi.codeSize = spirv_bytes;
  smi.pCode = spirv;
  VkShaderModule sm;
  VkResult r = vkCreateShaderModule(dev_, &smi, nullptr, &sm);
  if (r != VK_SUCCESS) {
    if (err) *err = vkerr("vkCreateShaderModule", r);
    return false;
  }
  const uint32_t spec_data[2] = {local_size_x, spec_id1};
  const VkSpecializationMapEntry me[2] = {{0, 0, sizeof(uint32_t)}, {1, sizeof(uint32_t), sizeof(uint32_t)}};
  VkSpecializationInfo spec{spec_id1 ? 2u : 1u, me, sizeof(spec_data), spec_data};
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  st.module = sm;
  st.pName = "main";
  st.pSpecializationInfo = &spec;
  if (required_subgroup && sg_control_ && required_subgroup >= min_subgroup_ && required_subgroup <= max_subgroup_ &&
      local_size_x % required_subgroup == 0) {
    rss.requiredSubgroupSize = required_subgroup;
    st.pNext = &rss;
    if (full_subgroups_) st.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    out.subgroup_size = required_subgroup;
  }
  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpi.stage = st;
  cpi.layout = out.layout;
  r = vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &cpi, nullptr, &out.pipe);
  vkDestroyShaderModule(dev_, sm, nullptr);
  if (r != VK_SUCCESS) {
    if (err) *err = vkerr("vkCreateComputePipelines", r);
    return false;
  }
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n_buffers};
  VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpi.maxSets = 1;
  dpi.poolSizeCount = 1;
  dpi.pPoolSizes = &ps;
  vkCreateDescriptorPool(dev_, &dpi, nullptr, &out.pool);
  VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsai.descriptorPool = out.pool;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &out.dsl;
  vkAllocateDescriptorSets(dev_, &dsai, &out.set);
  return true;
}

void Context::bind_buffers(Pipeline& p, const std::vector<const Buffer*>& bufs) {
  std::vector<VkDescriptorBufferInfo> info(bufs.size());
  std::vector<VkWriteDescriptorSet> w(bufs.size());
  for (size_t i = 0; i < bufs.size(); ++i) {
    info[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
    w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w[i].dstSet = p.set;
    w[i].dstBinding = static_cast<uint32_t>(i);
    w[i].descriptorCount = 1;
    w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[i].pBufferInfo = &info[i];
  }
  vkUpdateDescriptorSets(dev_, static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
}

void Context::destroy(Pipeline& p) {
  if (p.pool) vkDestroyDescriptorPool(dev_, p.pool, nullptr);
  if (p.pipe) vkDestroyPipeline(dev_, p.pipe, nullptr);
  if (p.layout) vkDestroyPipelineLayout(dev_, p.layout, nullptr);
  if (p.dsl) vkDestroyDescriptorSetLayout(dev_, p.dsl, nullptr);
  p = Pipeline{};
}

}  // namespace sub4::vk
