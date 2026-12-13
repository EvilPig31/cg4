#pragma once
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <string>
#include <vector>

namespace texture {

struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t mipLevels = 1;
};

// Загружает изображение из файла и создаёт текстуру в VRAM с мипмапами.
// Возвращает false, если файл не найден или не удалось создать.
bool loadFromFile(VkPhysicalDevice physicalDevice, VkDevice device, VmaAllocator allocator,
                  VkCommandPool commandPool, VkQueue graphicsQueue,
                  const std::string& filename, Texture& out);

// Создаёт процедурную текстуру (шахматка, градиент, шум) без файла.
bool createProcedural(VkPhysicalDevice physicalDevice, VkDevice device, VmaAllocator allocator,
                      VkCommandPool commandPool, VkQueue graphicsQueue,
                      int type, Texture& out);

void destroy(VkDevice device, VmaAllocator allocator, Texture& t);

} // namespace texture