#include "texture.hpp"
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#include <iostream>
#include <cmath>
#include <algorithm>

namespace texture {

namespace {

void transitionImageLayout(VkCommandBuffer cmd, VkImage image, uint32_t level,
                           VkImageLayout oldLayout, VkImageLayout newLayout,
                           VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                           VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = level;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

VkCommandBuffer beginSingleTimeCommands(VkDevice device, VkCommandPool pool) {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandPool = pool;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(device, &ai, &cmd);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    return cmd;
}

void endSingleTimeCommands(VkDevice device, VkQueue queue, VkCommandPool pool, VkCommandBuffer cmd) {
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    vkFreeCommandBuffers(device, pool, 1, &cmd);
}

bool createTextureFromPixels(VkPhysicalDevice physicalDevice, VkDevice device, VmaAllocator allocator,
                             VkCommandPool commandPool, VkQueue graphicsQueue,
                             const unsigned char* pixels, int width, int height, Texture& out) {
    const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;

    // Проверяем поддержку блита для мипмапов
    VkFormatProperties fmtProps{};
    vkGetPhysicalDeviceFormatProperties(physicalDevice, format, &fmtProps);
    const VkFormatFeatureFlags blitFlags = VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                                           VK_FORMAT_FEATURE_BLIT_DST_BIT |
                                           VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    const bool canBlit = (fmtProps.optimalTilingFeatures & blitFlags) == blitFlags;
    out.mipLevels = canBlit ? uint32_t(std::floor(std::log2(float(std::max(width, height))))) + 1 : 1;

    // Staging-буфер с пикселями
    const VkDeviceSize imageSize = VkDeviceSize(width) * VkDeviceSize(height) * 4;
    VkBuffer stagingBuffer;
    VmaAllocation stagingAlloc;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = imageSize;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_CPU_ONLY;
    if (vmaCreateBuffer(allocator, &bi, &ai, &stagingBuffer, &stagingAlloc, nullptr) != VK_SUCCESS)
        return false;
    void* data;
    vmaMapMemory(allocator, stagingAlloc, &data);
    memcpy(data, pixels, imageSize);
    vmaUnmapMemory(allocator, stagingAlloc);

    // Изображение в VRAM
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {uint32_t(width), uint32_t(height), 1};
    ici.mipLevels = out.mipLevels;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo aaci{};
    aaci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(allocator, &ici, &aaci, &out.image, &out.allocation, nullptr) != VK_SUCCESS) {
        vmaDestroyBuffer(allocator, stagingBuffer, stagingAlloc);
        return false;
    }

    VkCommandBuffer cmd = beginSingleTimeCommands(device, commandPool);

    // Все уровни: UNDEFINED -> TRANSFER_DST
    for (uint32_t i = 0; i < out.mipLevels; ++i)
        transitionImageLayout(cmd, out.image, i,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            0, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

    // Копируем пиксели в уровень 0
    VkBufferImageCopy copy{};
    copy.bufferOffset = 0;
    copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    copy.imageSubresource.mipLevel = 0;
    copy.imageSubresource.baseArrayLayer = 0;
    copy.imageSubresource.layerCount = 1;
    copy.imageExtent = {uint32_t(width), uint32_t(height), 1};
    vkCmdCopyBufferToImage(cmd, stagingBuffer, out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

    // Строим мипмапы блитом
    int32_t mw = width, mh = height;
    for (uint32_t i = 1; i < out.mipLevels; ++i) {
        transitionImageLayout(cmd, out.image, i - 1,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        int32_t nw = std::max(mw / 2, 1);
        int32_t nh = std::max(mh / 2, 1);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i - 1, 0, 1};
        blit.srcOffsets[1] = {mw, mh, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i, 0, 1};
        blit.dstOffsets[1] = {nw, nh, 1};
        vkCmdBlitImage(cmd, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
        transitionImageLayout(cmd, out.image, i - 1,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        mw = nw; mh = nh;
    }
    transitionImageLayout(cmd, out.image, out.mipLevels - 1,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

    endSingleTimeCommands(device, graphicsQueue, commandPool, cmd);
    vmaDestroyBuffer(allocator, stagingBuffer, stagingAlloc);

    // Image view
    VkImageViewCreateInfo vici{};
    vici.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vici.image = out.image;
    vici.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vici.format = format;
    vici.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, out.mipLevels, 0, 1};
    if (vkCreateImageView(device, &vici, nullptr, &out.view) != VK_SUCCESS)
        return false;

    return true;
}

} // namespace

bool loadFromFile(VkPhysicalDevice physicalDevice, VkDevice device, VmaAllocator allocator,
                  VkCommandPool commandPool, VkQueue graphicsQueue,
                  const std::string& filename, Texture& out) {
    int w, h, channels;
    stbi_uc* pixels = stbi_load(filename.c_str(), &w, &h, &channels, STBI_rgb_alpha);
    if (!pixels) {
        std::cerr << "Failed to load texture: " << filename << " (" << stbi_failure_reason() << ")\n";
        return false;
    }
    bool ok = createTextureFromPixels(physicalDevice, device, allocator, commandPool, graphicsQueue,
                                      pixels, w, h, out);
    stbi_image_free(pixels);
    return ok;
}

bool createProcedural(VkPhysicalDevice physicalDevice, VkDevice device, VmaAllocator allocator,
                      VkCommandPool commandPool, VkQueue graphicsQueue,
                      int type, Texture& out) {
    const int size = 256;
    std::vector<unsigned char> pixels(size * size * 4);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            int idx = (y * size + x) * 4;
            if (type == 0) {
                // Шахматка
                int cell = 16;
                int c = ((x / cell) + (y / cell)) % 2;
                pixels[idx+0] = c ? 220 : 60;
                pixels[idx+1] = c ? 220 : 60;
                pixels[idx+2] = c ? 240 : 80;
                pixels[idx+3] = 255;
            } else if (type == 1) {
                // Градиент
                pixels[idx+0] = (unsigned char)(x * 255 / size);
                pixels[idx+1] = (unsigned char)(y * 255 / size);
                pixels[idx+2] = 128;
                pixels[idx+3] = 255;
            } else {
                // Шум
                int v = (int)(std::sin(x * 0.3f) * std::cos(y * 0.3f) * 127.0f + 128.0f);
                pixels[idx+0] = (unsigned char)v;
                pixels[idx+1] = (unsigned char)((v + 40) % 256);
                pixels[idx+2] = (unsigned char)((v + 80) % 256);
                pixels[idx+3] = 255;
            }
        }
    }
    return createTextureFromPixels(physicalDevice, device, allocator, commandPool, graphicsQueue,
                                   pixels.data(), size, size, out);
}

void destroy(VkDevice device, VmaAllocator allocator, Texture& t) {
    if (t.view) vkDestroyImageView(device, t.view, nullptr);
    if (t.image) vmaDestroyImage(allocator, t.image, t.allocation);
    t = {};
}

} // namespace texture