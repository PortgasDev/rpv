// Test-only Vulkan layer: makes the card look full to one player, without filling it.
//
//   d=$(mktemp -d); gcc -shared -fPIC -O2 -o $d/libfake.so scripts/fake-full-vram.c -lpthread
//   echo '{"file_format_version":"1.2.0","layer":{"name":"VK_LAYER_RPV_fake_full_vram","type":"GLOBAL",
//     "library_path":"./libfake.so","api_version":"1.4.0","implementation_version":"1",
//     "description":"test only"}}' > $d/fake.json
//   VK_ADD_LAYER_PATH=$d VK_INSTANCE_LAYERS=VK_LAYER_RPV_fake_full_vram FAKE_VRAM=$d/ctl rpv video.mkv
//
// $FAKE_VRAM holds "<MiB> <mode>" and may change while the player runs ("-1 0": the real card):
//   0  the driver only reports that many MiB free; every allocation still works
//   1  as 0, and every device-local allocation fails
//   2  a card with room for that many MiB of this process; what goes over it fails
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

static PFN_vkGetInstanceProcAddr gipa;
static PFN_vkGetDeviceProcAddr gdpa;
static PFN_vkAllocateMemory next_alloc;
static PFN_vkFreeMemory next_free;
static PFN_vkGetPhysicalDeviceMemoryProperties next_mem;
static PFN_vkGetPhysicalDeviceMemoryProperties2 next_mem2;
static VkPhysicalDeviceMemoryProperties mem;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static struct { VkDeviceMemory memory; VkDeviceSize size; } held[65536];
static VkDeviceSize used;

static void control(long *mib, long *mode) {
  *mib = -1, *mode = 0;
  const char *path = getenv("FAKE_VRAM");
  FILE *f = path ? fopen(path, "r") : NULL;
  if (!f) return;
  if (fscanf(f, "%ld %ld", mib, mode) < 1) *mib = -1;
  fclose(f);
}

static VKAPI_ATTR void VKAPI_CALL f_mem2(VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties2 *out) {
  next_mem2(pd, out);
  long mib, mode;
  control(&mib, &mode);
  VkDeviceSize room = mib < 0 ? ~0ull >> 1 : (VkDeviceSize)mib << 20;
  if (mode == 2) room = room > used ? room - used : 0;
  for (VkBaseOutStructure *s = out->pNext; s; s = s->pNext) {
    if (s->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) continue;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT *b = (void *)s;
    for (uint32_t i = 0; i < out->memoryProperties.memoryHeapCount; i++) {
      if (!(out->memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
      VkDeviceSize real = b->heapBudget[i] > b->heapUsage[i] ? b->heapBudget[i] - b->heapUsage[i] : 0;
      if (real > room) b->heapBudget[i] = b->heapUsage[i] + room;
      // The real card too: another program may fill it in the middle of a run.
      static long said[3] = {-1, -1, -1};
      long now[3] = {used >> 20, real >> 20, (real < room ? real : room) >> 20};
      if (now[0] == said[0] && labs(now[1] - said[1]) < 64 && labs(now[2] - said[2]) < 64) continue;
      memcpy(said, now, sizeof said);
      fprintf(stderr, "fake-vram: %ld MiB held, %ld free, %ld told\n", now[0], now[1], now[2]);
    }
  }
}

static VKAPI_ATTR VkResult VKAPI_CALL f_alloc(VkDevice d, const VkMemoryAllocateInfo *i, const VkAllocationCallbacks *a, VkDeviceMemory *m) {
  if (!(mem.memoryTypes[i->memoryTypeIndex].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return next_alloc(d, i, a, m);
  long mib, mode;
  control(&mib, &mode);
  pthread_mutex_lock(&lock);
  VkResult r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
  if (mode == 1 || (mode == 2 && used + i->allocationSize > (VkDeviceSize)mib << 20))
    fprintf(stderr, "fake-vram: refused %.1f MiB, %.1f held\n", i->allocationSize / 1048576.0, used / 1048576.0);
  else if (!(r = next_alloc(d, i, a, m)))
    for (int k = 0; k < 65536; k++)
      if (!held[k].memory) {
        held[k].memory = *m, held[k].size = i->allocationSize, used += i->allocationSize;
        break;
      }
  pthread_mutex_unlock(&lock);
  return r;
}

static VKAPI_ATTR void VKAPI_CALL f_free(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks *a) {
  pthread_mutex_lock(&lock);
  for (int k = 0; m && k < 65536; k++)
    if (held[k].memory == m) {
      used -= held[k].size, held[k].memory = VK_NULL_HANDLE;
      break;
    }
  pthread_mutex_unlock(&lock);
  next_free(d, m, a);
}

static VKAPI_ATTR VkResult VKAPI_CALL f_instance(const VkInstanceCreateInfo *ci, const VkAllocationCallbacks *a, VkInstance *out) {
  VkLayerInstanceCreateInfo *l = (void *)ci->pNext;
  while (l && !(l->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && l->function == VK_LAYER_LINK_INFO)) l = (void *)l->pNext;
  if (!l) return VK_ERROR_INITIALIZATION_FAILED;
  gipa = l->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  l->u.pLayerInfo = l->u.pLayerInfo->pNext;
  VkResult r = ((PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance"))(ci, a, out);
  if (r) return r;
  next_mem = (void *)gipa(*out, "vkGetPhysicalDeviceMemoryProperties");
  next_mem2 = (void *)gipa(*out, "vkGetPhysicalDeviceMemoryProperties2");
  return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL f_device(VkPhysicalDevice pd, const VkDeviceCreateInfo *ci, const VkAllocationCallbacks *a, VkDevice *out) {
  VkLayerDeviceCreateInfo *l = (void *)ci->pNext;
  while (l && !(l->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && l->function == VK_LAYER_LINK_INFO)) l = (void *)l->pNext;
  if (!l) return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetInstanceProcAddr g = l->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  gdpa = l->u.pLayerInfo->pfnNextGetDeviceProcAddr;
  l->u.pLayerInfo = l->u.pLayerInfo->pNext;
  VkResult r = ((PFN_vkCreateDevice)g(NULL, "vkCreateDevice"))(pd, ci, a, out);
  if (r) return r;
  next_mem(pd, &mem);
  next_alloc = (void *)gdpa(*out, "vkAllocateMemory");
  next_free = (void *)gdpa(*out, "vkFreeMemory");
  return r;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL f_gdpa(VkDevice d, const char *n) {
  if (!strcmp(n, "vkAllocateMemory")) return (void *)f_alloc;
  if (!strcmp(n, "vkFreeMemory")) return (void *)f_free;
  if (!strcmp(n, "vkGetDeviceProcAddr")) return (void *)f_gdpa;
  return gdpa(d, n);
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL f_gipa(VkInstance i, const char *n) {
  if (!strcmp(n, "vkGetInstanceProcAddr")) return (void *)f_gipa;
  if (!strcmp(n, "vkCreateInstance")) return (void *)f_instance;
  if (!strcmp(n, "vkCreateDevice")) return (void *)f_device;
  if (!strcmp(n, "vkGetPhysicalDeviceMemoryProperties2") || !strcmp(n, "vkGetPhysicalDeviceMemoryProperties2KHR")) return (void *)f_mem2;
  if (!strcmp(n, "vkAllocateMemory") || !strcmp(n, "vkFreeMemory") || !strcmp(n, "vkGetDeviceProcAddr")) return f_gdpa(NULL, n);
  return gipa ? gipa(i, n) : NULL;
}

__attribute__((visibility("default"))) VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *v) {
  v->loaderLayerInterfaceVersion = 2;
  v->pfnGetInstanceProcAddr = f_gipa;
  v->pfnGetDeviceProcAddr = f_gdpa;
  v->pfnGetPhysicalDeviceProcAddr = NULL;
  return VK_SUCCESS;
}
