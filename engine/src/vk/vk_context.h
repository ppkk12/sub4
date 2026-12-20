// Vulkan 1.3 compute context with an explicit VRAM budget.
//
// Every allocation that lands in a DEVICE_LOCAL heap is counted against `vram_limit` (3,584 MiB by
// default) *and* checked against the VK_EXT_memory_budget heap budget before it is made. Allocations
// that would exceed either are refused, so WDDM never gets the chance to silently demote Sub4's memory
// to Shared GPU Memory. There is no fallback to host memory for DEVICE_LOCAL requests.
// On an integrated GPU all of it is system RAM anyway and the OS budget shrinks whenever other programs use the GPU,
// so going over the OS budget only prints a warning there. The Sub4 limit is enforced on every device.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "vk/vk_loader.h"

namespace sub4::vk {

inline constexpr uint64_t kVramBudgetBytes = 3584ull << 20;

struct ContextOptions {
  int      device_index = -1;          // -1: prefer discrete, then integrated
  uint64_t vram_limit = kVramBudgetBytes;
  bool     scale_to_device = false;    // discrete GPU: raise vram_limit to the OS budget minus a margin
  bool     abort_on_budget_violation = false;  // engine runtime sets true; tests probe the refusal
  uint64_t os_budget_for_test = 0;     // not 0: pretend the OS budget of every heap is this small
};

// HostStaging: CPU writes, GPU reads. HostReadback: GPU writes, CPU reads (prefers HOST_CACHED).
enum class Placement { DeviceLocal, HostStaging, HostReadback };

struct Buffer {
  VkBuffer       buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkDeviceSize   size = 0;
  void*          mapped = nullptr;
  bool           counted = false;  // lives in a DEVICE_LOCAL heap -> counted in the VRAM budget
  VkDeviceSize   alloc_size = 0;
};

struct HeapBudget {
  uint64_t size = 0, budget = 0, usage = 0;
  bool     device_local = false;
};

struct Pipeline {
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout      layout = VK_NULL_HANDLE;
  VkPipeline            pipe = VK_NULL_HANDLE;
  VkDescriptorPool      pool = VK_NULL_HANDLE;
  VkDescriptorSet       set = VK_NULL_HANDLE;
  uint32_t              n_buffers = 0;
  uint32_t              push_bytes = 0;
  uint32_t              subgroup_size = 0;  // 0 = driver's choice
};

class Context {
 public:
  ~Context();
  bool init(const ContextOptions& opt, std::string* err);
  void print_summary() const;

  bool alloc(VkDeviceSize size, VkBufferUsageFlags usage, Placement where, Buffer& out, std::string* err);
  void free(Buffer& b);
  bool upload(Buffer& dst, const void* src, size_t bytes, std::string* err);    // via a staging buffer
  bool download(Buffer& src, void* dst, size_t bytes, std::string* err);

  bool create_pipeline(const uint32_t* spirv, size_t spirv_bytes, uint32_t n_buffers, uint32_t push_bytes,
                       uint32_t local_size_x, uint32_t required_subgroup, Pipeline& out, std::string* err,
                       uint32_t spec_id1 = 0);  // value for constant_id = 1 (0: leave default)
  void bind_buffers(Pipeline& p, const std::vector<const Buffer*>& bufs);
  void destroy(Pipeline& p);

  // Records with `rec` into a one-shot command buffer on the compute queue, submits and waits.
  bool run(const std::function<void(VkCommandBuffer)>& rec, std::string* err);

  // Aborts if Sub4 holds more than the VRAM limit, or (discrete GPUs) a DEVICE_LOCAL heap is over its OS budget.
  void assert_vram_budget(const char* where) const;

  std::vector<HeapBudget> heap_budgets() const;
  uint64_t vram_used() const { return vram_used_; }
  uint64_t vram_peak() const { return vram_peak_; }
  uint64_t vram_limit() const { return opt_.vram_limit; }

  VkDevice         device() const { return dev_; }
  VkQueue          compute_queue() const { return compute_q_; }
  VkQueue          transfer_queue() const { return transfer_q_; }
  uint32_t         compute_family() const { return compute_family_; }
  uint32_t         transfer_family() const { return transfer_family_; }
  uint64_t         max_storage_range() const { return props_.limits.maxStorageBufferRange; }
  bool             full_subgroups() const { return full_subgroups_; }
  bool             integrated() const { return props_.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU; }
  const char*      device_name() const { return props_.deviceName; }
  float            timestamp_period_ns() const { return props_.limits.timestampPeriod; }
  bool             timestamps() const { return ts_valid_bits_ > 0; }
  uint32_t         max_shared_bytes() const { return props_.limits.maxComputeSharedMemorySize; }
  uint32_t         subgroup_size() const { return subgroup_size_; }
  uint32_t         min_subgroup() const { return min_subgroup_; }
  uint32_t         max_subgroup() const { return max_subgroup_; }
  bool             subgroup_size_control() const { return sg_control_; }
  bool             has_dedicated_transfer() const { return transfer_family_ != compute_family_; }

 private:
  int  find_type(uint32_t bits, VkMemoryPropertyFlags need, VkMemoryPropertyFlags avoid, bool want_device_heap) const;
  void warn_os_budget(const std::string& why) const;  // integrated GPUs, once per context
  bool check_budget(uint32_t heap, VkDeviceSize size, std::string* err) const;

  ContextOptions                   opt_;
  VkInstance                       inst_ = VK_NULL_HANDLE;
  VkPhysicalDevice                 phys_ = VK_NULL_HANDLE;
  VkDevice                         dev_ = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties       props_{};
  VkPhysicalDeviceMemoryProperties mem_{};
  VkQueue                          compute_q_ = VK_NULL_HANDLE, transfer_q_ = VK_NULL_HANDLE;
  uint32_t                         compute_family_ = 0, transfer_family_ = 0;
  uint32_t                         ts_valid_bits_ = 0;
  uint32_t                         subgroup_size_ = 0, min_subgroup_ = 0, max_subgroup_ = 0;
  bool                             sg_control_ = false, full_subgroups_ = false;
  VkCommandPool                    pool_ = VK_NULL_HANDLE;
  VkFence                          fence_ = VK_NULL_HANDLE;
  uint64_t                         vram_used_ = 0, vram_peak_ = 0;
  mutable bool                     os_budget_warned_ = false;
};

}  // namespace sub4::vk
