#include "vk/vk_loader.h"

#include <windows.h>

namespace sub4::vk {

#define SUB4_DEF(name) PFN_##name name = nullptr;
SUB4_VK_GLOBAL_FUNCS(SUB4_DEF)
SUB4_VK_INSTANCE_FUNCS(SUB4_DEF)
SUB4_VK_DEVICE_FUNCS(SUB4_DEF)
#undef SUB4_DEF

namespace {
PFN_vkGetInstanceProcAddr g_gipa = nullptr;
}

bool load_vulkan_library() {
  if (g_gipa) return true;
  HMODULE m = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!m) return false;
  g_gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
      reinterpret_cast<void*>(GetProcAddress(m, "vkGetInstanceProcAddr")));
  if (!g_gipa) return false;
#define SUB4_LOAD(name) name = reinterpret_cast<PFN_##name>(g_gipa(nullptr, #name));
  SUB4_VK_GLOBAL_FUNCS(SUB4_LOAD)
#undef SUB4_LOAD
  return vkCreateInstance != nullptr;
}

void load_instance_functions(VkInstance instance) {
#define SUB4_LOAD(name) name = reinterpret_cast<PFN_##name>(g_gipa(instance, #name));
  SUB4_VK_INSTANCE_FUNCS(SUB4_LOAD)
#undef SUB4_LOAD
}

void load_device_functions(VkDevice device) {
#define SUB4_LOAD(name) name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(device, #name));
  SUB4_VK_DEVICE_FUNCS(SUB4_LOAD)
#undef SUB4_LOAD
}

}  // namespace sub4::vk
