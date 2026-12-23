#include "application.hpp"
#include "graphics.hpp"
#include "graphics_internal.hpp"
#include "texture.hpp"
#include <imgui.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/constants.hpp>
#include <array>
#include <iostream>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <filesystem>
#include <vector>
#include <string>

namespace application {

struct Vertex {
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec2 uv;

    static VkVertexInputBindingDescription getBindingDescription() {
        VkVertexInputBindingDescription b{};
        b.binding = 0;
        b.stride = sizeof(Vertex);
        b.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        return b;
    }
    static std::array<VkVertexInputAttributeDescription, 3> getAttributeDescriptions() {
        std::array<VkVertexInputAttributeDescription, 3> a{};
        a[0].binding = 0; a[0].location = 0;
        a[0].format = VK_FORMAT_R32G32B32_SFLOAT;
        a[0].offset = offsetof(Vertex, pos);
        a[1].binding = 0; a[1].location = 1;
        a[1].format = VK_FORMAT_R32G32B32_SFLOAT;
        a[1].offset = offsetof(Vertex, normal);
        a[2].binding = 0; a[2].location = 2;
        a[2].format = VK_FORMAT_R32G32_SFLOAT;
        a[2].offset = offsetof(Vertex, uv);
        return a;
    }
};

struct V3 { float x, y, z; };
static float dot3(V3 a, V3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static V3 cross3(V3 a, V3 b) { return { a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x }; }
static V3 norm3(V3 a) { float l = std::sqrt(dot3(a, a)); return { a.x/l, a.y/l, a.z/l }; }
static std::vector<std::string> scanTextureFolder(const std::string& folder) {
    std::vector<std::string> result;
    std::error_code ec;
    if (!std::filesystem::exists(folder, ec)) {
        std::filesystem::create_directories(folder, ec);
        return result;
    }
    const std::vector<std::string> exts = {".png", ".jpg", ".jpeg", ".bmp", ".tga"};
    for (const auto& entry : std::filesystem::directory_iterator(folder, ec)) {
        if (!entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        for (const auto& e : exts) {
            if (ext == e) {
                result.push_back(entry.path().string());
                break;
            }
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}

static void generateDodecahedron(std::vector<Vertex>& verts, std::vector<uint32_t>& idx) {
    const float phi = (1.0f + std::sqrt(5.0f)) / 2.0f;
    const float ip = 1.0f / phi;

    std::vector<V3> pts;
    for (float x : {-1.0f, 1.0f})
        for (float y : {-1.0f, 1.0f})
            for (float z : {-1.0f, 1.0f})
                pts.push_back({x, y, z});
    for (float a : {-1.0f, 1.0f})
        for (float b : {-1.0f, 1.0f}) {
            pts.push_back({0.0f, a*ip, b*phi});
            pts.push_back({a*ip, b*phi, 0.0f});
            pts.push_back({a*phi, 0.0f, b*ip});
        }

    std::vector<V3> faceNormals;
    for (float a : {-1.0f, 1.0f})
        for (float b : {-1.0f, 1.0f}) {
            faceNormals.push_back(norm3({0.0f, a*phi, b}));
            faceNormals.push_back(norm3({a, 0.0f, b*phi}));
            faceNormals.push_back(norm3({a*phi, b, 0.0f}));
        }

    verts.clear();
    idx.clear();

    for (V3 n : faceNormals) {
        std::vector<std::pair<float,int>> proj(pts.size());
        for (size_t i = 0; i < pts.size(); ++i)
            proj[i] = std::make_pair(dot3(pts[i], n), int(i));
        std::sort(proj.begin(), proj.end(),
                  [](auto& a, auto& b){ return a.first > b.first; });
        std::vector<int> face;
        for (int j = 0; j < 5; ++j) face.push_back(proj[j].second);

        V3 c{0,0,0};
        for (int i : face) { c.x += pts[i].x; c.y += pts[i].y; c.z += pts[i].z; }
        c = {c.x/5, c.y/5, c.z/5};

        V3 axis = (std::fabs(n.x) < 0.9f) ? V3{1,0,0} : V3{0,1,0};
        V3 u = norm3(cross3(n, axis));
        V3 w = cross3(n, u);

        std::vector<std::pair<float,int>> ang;
        for (int i : face) {
            V3 rel = {pts[i].x - c.x, pts[i].y - c.y, pts[i].z - c.z};
            ang.push_back(std::make_pair(std::atan2(dot3(rel, w), dot3(rel, u)), i));
        }
        std::sort(ang.begin(), ang.end());

        float maxR = 0.0f;
        std::vector<std::pair<float,float>> uv5(5);
        for (int j = 0; j < 5; ++j) {
            V3 rel = {pts[ang[j].second].x - c.x,
                      pts[ang[j].second].y - c.y,
                      pts[ang[j].second].z - c.z};
            uv5[j] = std::make_pair(dot3(rel, u), dot3(rel, w));
            maxR = std::max(maxR, std::sqrt(dot3(rel, rel)));
        }
        if (maxR < 1e-6f) maxR = 1.0f;

        uint32_t base = uint32_t(verts.size());
        for (int j = 0; j < 5; ++j) {
            Vertex v;
            int pi = ang[j].second;
            v.pos    = glm::vec3(pts[pi].x, pts[pi].y, pts[pi].z);
            v.normal = glm::vec3(n.x, n.y, n.z);
            v.uv     = glm::vec2(uv5[j].first / maxR * 0.5f + 0.5f,
                                 uv5[j].second / maxR * 0.5f + 0.5f);
            verts.push_back(v);
        }
        idx.push_back(base+0); idx.push_back(base+1); idx.push_back(base+2);
        idx.push_back(base+0); idx.push_back(base+2); idx.push_back(base+3);
        idx.push_back(base+0); idx.push_back(base+3); idx.push_back(base+4);
    }
}

static void generateFloor(std::vector<Vertex>& verts, std::vector<uint32_t>& idx) {
    const float size = 10.0f;
    const float y = -2.0f;
    verts = {
        {{-size, y, -size}, {0, 1, 0}, {0, 0}},
        {{ size, y, -size}, {0, 1, 0}, {5, 0}},
        {{ size, y,  size}, {0, 1, 0}, {5, 5}},
        {{-size, y,  size}, {0, 1, 0}, {0, 5}},
    };
    idx = {0, 1, 2, 0, 2, 3};
}

struct alignas(16) SceneData {
    glm::mat4 view;
    glm::mat4 proj;
    glm::vec4 cameraPos;
    glm::vec4 ambientColorIntensity;
    glm::vec4 lightDirectionIntensity;
    glm::vec4 lightColor;
};

struct alignas(16) ModelData {
    glm::mat4 model;
    glm::vec4 albedo;
    glm::vec4 specularShininess;
};

struct PushConstants {
    glm::mat4 lightViewProj;
    float shadowBias;
    float shadowEnabled;
    float padding[2];
};

VkBuffer vertexBuffer; VmaAllocation vertexAlloc;
VkBuffer indexBuffer; VmaAllocation indexAlloc;
VkBuffer floorVertexBuffer; VmaAllocation floorVertexAlloc;
VkBuffer floorIndexBuffer; VmaAllocation floorIndexAlloc;
uint32_t floorIndexCount = 0;

VkBuffer sceneBuf; VmaAllocation sceneAlloc;
VkBuffer modelBuf; VmaAllocation modelAlloc;
VkDeviceSize modelStride = 0;

VkDescriptorSetLayout sceneLayout;
VkDescriptorSetLayout modelLayout;
VkDescriptorPool descPool;
VkDescriptorSet sceneSet;
VkDescriptorSet modelSet;
VkSampler sampler = VK_NULL_HANDLE;

VkImage shadowImage = VK_NULL_HANDLE;
VmaAllocation shadowAllocation = VK_NULL_HANDLE;
VkImageView shadowView = VK_NULL_HANDLE;
VkSampler shadowSampler = VK_NULL_HANDLE;
VkFormat shadowFormat = VK_FORMAT_UNDEFINED;

VkPipeline shadowPipeline = VK_NULL_HANDLE;
VkPipelineLayout shadowPipelineLayout = VK_NULL_HANDLE;
const uint32_t SHADOW_MAP_SIZE = 2048;
bool shadowInitialized = false;

VkPipelineLayout pipelineLayout;
VkPipeline pipeline;

VkCommandPool stagingPool;
VkCommandBuffer stagingCmd;

std::vector<texture::Texture> textures;
std::vector<std::string> textureNames;
int currentTexture = 0;

struct Camera {
    glm::vec3 position = glm::vec3(0.0f, 2.0f, 5.0f);
    float yaw = -90.0f, pitch = -21.8f, fov = 45.0f;
} camera;

struct Light {
    glm::vec3 direction = glm::normalize(glm::vec3(0.5f, -1.0f, -0.5f));
    glm::vec3 color = glm::vec3(1.0f, 1.0f, 1.0f);
    float intensity = 1.0f;
} light;

struct Material {
    glm::vec3 albedo = glm::vec3(1.0f, 1.0f, 1.0f);
    glm::vec3 specularColor = glm::vec3(1.0f, 1.0f, 1.0f);
    float shininess = 32.0f;
} material;

glm::vec3 ambientColor = glm::vec3(0.15f, 0.15f, 0.15f);
float ambientIntensity = 0.3f;

float shadowOrthoSize = 10.0f;
float shadowDepthBias = 0.005f;
bool enableShadows = true;

static void createStaging() {
    auto& c = graphics::internal::context;
    VkCommandPoolCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pi.queueFamilyIndex = c.graphics_queue_index;
    vkCreateCommandPool(c.device, &pi, nullptr, &stagingPool);
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandPool = stagingPool;
    ai.commandBufferCount = 1;
    vkAllocateCommandBuffers(c.device, &ai, &stagingCmd);
}

bool createShadowResources() {
    auto& c = graphics::internal::context;
    const VkFormat candidates[] = {
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_D16_UNORM
    };
    for (VkFormat format : candidates) {
        VkFormatProperties props;
        vkGetPhysicalDeviceFormatProperties(c.physical_device, format, &props);
        if ((props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
            (props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
            shadowFormat = format;
            break;
        }
    }
    if (shadowFormat == VK_FORMAT_UNDEFINED) return false;

    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.extent = {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.format = shadowFormat;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    if (vmaCreateImage(c.allocator, &imageInfo, &allocInfo, &shadowImage, &shadowAllocation, nullptr) != VK_SUCCESS)
        return false;

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = shadowImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = shadowFormat;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};

    if (vkCreateImageView(c.device, &viewInfo, nullptr, &shadowView) != VK_SUCCESS)
        return false;

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.compareEnable = VK_TRUE;
    samplerInfo.compareOp = VK_COMPARE_OP_LESS;
    samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = 1.0f;

    if (vkCreateSampler(c.device, &samplerInfo, nullptr, &shadowSampler) != VK_SUCCESS)
        return false;

    return true;
}

bool createShadowPipeline() {
    auto& c = graphics::internal::context;

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(PushConstants);

    VkDescriptorSetLayout shadowLayouts[1] = {modelLayout};
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = shadowLayouts;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;

    if (vkCreatePipelineLayout(c.device, &layoutInfo, nullptr, &shadowPipelineLayout) != VK_SUCCESS)
        return false;

    auto vertCode = graphics::readFile("shaders/shadow.vert.spv");
    VkShaderModule vertMod = graphics::createShaderModule(c.device, vertCode);

    VkPipelineShaderStageCreateInfo stageInfo{};
    stageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stageInfo.stage = VK_SHADER_STAGE_VERTEX_BIT;
    stageInfo.module = vertMod;
    stageInfo.pName = "main";

    auto bindDesc = Vertex::getBindingDescription();
    auto attrDesc = Vertex::getAttributeDescriptions();
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &bindDesc;
    vi.vertexAttributeDescriptionCount = (uint32_t)attrDesc.size();
    vi.pVertexAttributeDescriptions = attrDesc.data();

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.depthBiasEnable = VK_TRUE;
    rs.depthBiasConstantFactor = 0.0f;
    rs.depthBiasSlopeFactor = 0.0f;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;

    VkDynamicState dynStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 3;
    dyn.pDynamicStates = dynStates;
    VkPipelineRenderingCreateInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    renderingInfo.colorAttachmentCount = 0;
    renderingInfo.depthAttachmentFormat = shadowFormat;
    
    VkGraphicsPipelineCreateInfo pipeInfo{};
    pipeInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipeInfo.pNext = &renderingInfo;
    pipeInfo.stageCount = 1;
    pipeInfo.pStages = &stageInfo;
    pipeInfo.pVertexInputState = &vi;
    pipeInfo.pInputAssemblyState = &ia;
    pipeInfo.pViewportState = &vp;
    pipeInfo.pRasterizationState = &rs;
    pipeInfo.pMultisampleState = &ms;
    pipeInfo.pDepthStencilState = &ds;
    pipeInfo.pDynamicState = &dyn;
    pipeInfo.layout = shadowPipelineLayout;
    pipeInfo.renderPass = VK_NULL_HANDLE;
    pipeInfo.subpass = 0;

    bool ok = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &shadowPipeline) == VK_SUCCESS;
    vkDestroyShaderModule(c.device, vertMod, nullptr);
    return ok;
}

bool initialize() {
    createStaging();
    auto& c = graphics::internal::context;

    std::vector<Vertex> verts;
    std::vector<uint32_t> idx;
    generateDodecahedron(verts, idx);

    VkDeviceSize vbs = sizeof(verts[0]) * verts.size();
    VkBuffer svb; VmaAllocation svba;
    graphics::createBuffer(c.physical_device, c.device, c.allocator,
        vbs, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_ONLY, svb, svba);
    void* data;
    vmaMapMemory(c.allocator, svba, &data);
    memcpy(data, verts.data(), (size_t)vbs);
    vmaUnmapMemory(c.allocator, svba);
    graphics::createBuffer(c.physical_device, c.device, c.allocator,
        vbs, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VMA_MEMORY_USAGE_GPU_ONLY, vertexBuffer, vertexAlloc);
    graphics::copyBuffer(c.device, svb, vertexBuffer, vbs, c.graphics_queue, stagingPool);
    vmaDestroyBuffer(c.allocator, svb, svba);

    VkDeviceSize ibs = sizeof(idx[0]) * idx.size();
    VkBuffer sib; VmaAllocation siba;
    graphics::createBuffer(c.physical_device, c.device, c.allocator,
        ibs, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_ONLY, sib, siba);
    vmaMapMemory(c.allocator, siba, &data);
    memcpy(data, idx.data(), (size_t)ibs);
    vmaUnmapMemory(c.allocator, siba);
    graphics::createBuffer(c.physical_device, c.device, c.allocator,
        ibs, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        VMA_MEMORY_USAGE_GPU_ONLY, indexBuffer, indexAlloc);
    graphics::copyBuffer(c.device, sib, indexBuffer, ibs, c.graphics_queue, stagingPool);
    vmaDestroyBuffer(c.allocator, sib, siba);

    std::vector<Vertex> floorVerts;
    std::vector<uint32_t> floorIdx;
    generateFloor(floorVerts, floorIdx);

    VkDeviceSize fvbs = sizeof(floorVerts[0]) * floorVerts.size();
    VkBuffer fsvb; VmaAllocation fsvba;
    graphics::createBuffer(c.physical_device, c.device, c.allocator,
        fvbs, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_ONLY, fsvb, fsvba);
    vmaMapMemory(c.allocator, fsvba, &data);
    memcpy(data, floorVerts.data(), (size_t)fvbs);
    vmaUnmapMemory(c.allocator, fsvba);
    graphics::createBuffer(c.physical_device, c.device, c.allocator,
        fvbs, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VMA_MEMORY_USAGE_GPU_ONLY, floorVertexBuffer, floorVertexAlloc);
    graphics::copyBuffer(c.device, fsvb, floorVertexBuffer, fvbs, c.graphics_queue, stagingPool);
    vmaDestroyBuffer(c.allocator, fsvb, fsvba);

    VkDeviceSize fibs = sizeof(floorIdx[0]) * floorIdx.size();
    VkBuffer fsib; VmaAllocation fsiba;
    graphics::createBuffer(c.physical_device, c.device, c.allocator,
        fibs, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_ONLY, fsib, fsiba);
    vmaMapMemory(c.allocator, fsiba, &data);
    memcpy(data, floorIdx.data(), (size_t)fibs);
    vmaUnmapMemory(c.allocator, fsiba);
    graphics::createBuffer(c.physical_device, c.device, c.allocator,
        fibs, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        VMA_MEMORY_USAGE_GPU_ONLY, floorIndexBuffer, floorIndexAlloc);
    graphics::copyBuffer(c.device, fsib, floorIndexBuffer, fibs, c.graphics_queue, stagingPool);
    vmaDestroyBuffer(c.allocator, fsib, fsiba);
    floorIndexCount = (uint32_t)floorIdx.size();

    graphics::createBuffer(c.physical_device, c.device, c.allocator,
        sizeof(SceneData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU, sceneBuf, sceneAlloc);

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(c.physical_device, &props);
    VkDeviceSize alignment = std::max<VkDeviceSize>(props.limits.minUniformBufferOffsetAlignment, 1);
    modelStride = (sizeof(ModelData) + alignment - 1) / alignment * alignment;

    graphics::createBuffer(c.physical_device, c.device, c.allocator,
        modelStride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU, modelBuf, modelAlloc);

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.anisotropyEnable = VK_FALSE;
    samplerInfo.maxAnisotropy = 1.0f;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = VK_LOD_CLAMP_NONE;
    samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
    if (vkCreateSampler(c.device, &samplerInfo, nullptr, &sampler) != VK_SUCCESS) {
        std::cerr << "Failed to create sampler\n";
        return false;
    }

    VkDescriptorSetLayoutBinding sceneBindings[2]{};
    sceneBindings[0].binding = 0;
    sceneBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    sceneBindings[0].descriptorCount = 1;
    sceneBindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    sceneBindings[1].binding = 1;
    sceneBindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    sceneBindings[1].descriptorCount = 1;
    sceneBindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 2;
    sli.pBindings = sceneBindings;
    vkCreateDescriptorSetLayout(c.device, &sli, nullptr, &sceneLayout);

    VkDescriptorSetLayoutBinding modelBindings[2]{};
    modelBindings[0].binding = 0;
    modelBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    modelBindings[0].descriptorCount = 1;
    modelBindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    modelBindings[1].binding = 1;
    modelBindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    modelBindings[1].descriptorCount = 1;
    modelBindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo mli{};
    mli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    mli.bindingCount = 2;
    mli.pBindings = modelBindings;
    vkCreateDescriptorSetLayout(c.device, &mli, nullptr, &modelLayout);

    VkDescriptorPoolSize poolSizes[3]{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[0].descriptorCount = 1;
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    poolSizes[1].descriptorCount = 1;
    poolSizes[2].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSizes[2].descriptorCount = 2;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.poolSizeCount = 3;
    dpi.pPoolSizes = poolSizes;
    dpi.maxSets = 2;
    vkCreateDescriptorPool(c.device, &dpi, nullptr, &descPool);

    VkDescriptorSetLayout layouts[2] = { sceneLayout, modelLayout };
    VkDescriptorSet sets[2];
    VkDescriptorSetAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = descPool;
    dai.descriptorSetCount = 2;
    dai.pSetLayouts = layouts;
    vkAllocateDescriptorSets(c.device, &dai, sets);
    sceneSet = sets[0];
    modelSet = sets[1];

    VkDescriptorBufferInfo sceneBI{};
    sceneBI.buffer = sceneBuf;
    sceneBI.range = sizeof(SceneData);
    VkWriteDescriptorSet w0{};
    w0.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w0.dstSet = sceneSet;
    w0.dstBinding = 0;
    w0.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w0.descriptorCount = 1;
    w0.pBufferInfo = &sceneBI;
    vkUpdateDescriptorSets(c.device, 1, &w0, 0, nullptr);

    VkDescriptorBufferInfo modelBI{};
    modelBI.buffer = modelBuf;
    modelBI.range = sizeof(ModelData);
    VkWriteDescriptorSet w1{};
    w1.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w1.dstSet = modelSet;
    w1.dstBinding = 0;
    w1.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    w1.descriptorCount = 1;
    w1.pBufferInfo = &modelBI;
    vkUpdateDescriptorSets(c.device, 1, &w1, 0, nullptr);

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(PushConstants);

    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 2;
    pli.pSetLayouts = layouts;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pushRange;
    vkCreatePipelineLayout(c.device, &pli, nullptr, &pipelineLayout);

    auto vertCode = graphics::readFile("shaders/shader.vert.spv");
    auto fragCode = graphics::readFile("shaders/shader.frag.spv");
    VkShaderModule vertMod = graphics::createShaderModule(c.device, vertCode);
    VkShaderModule fragMod = graphics::createShaderModule(c.device, fragCode);

    VkPipelineShaderStageCreateInfo ss[2]{};
    ss[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ss[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    ss[0].module = vertMod; ss[0].pName = "main";
    ss[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ss[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    ss[1].module = fragMod; ss[1].pName = "main";

    auto bindDesc = Vertex::getBindingDescription();
    auto attrDesc = Vertex::getAttributeDescriptions();
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &bindDesc;
    vi.vertexAttributeDescriptionCount = (uint32_t)attrDesc.size();
    vi.pVertexAttributeDescriptions = attrDesc.data();

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkDynamicState dyn[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    ds.dynamicStateCount = 2;
    ds.pDynamicStates = dyn;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo dss{};
    dss.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    dss.depthTestEnable = VK_TRUE;
    dss.depthWriteEnable = VK_TRUE;
    dss.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState ba{};
    ba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo bs{};
    bs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    bs.attachmentCount = 1;
    bs.pAttachments = &ba;

    VkGraphicsPipelineCreateInfo pi2{};
    pi2.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pi2.stageCount = 2;
    pi2.pStages = ss;
    pi2.pVertexInputState = &vi;
    pi2.pInputAssemblyState = &ia;
    pi2.pViewportState = &viewportState;
    pi2.pDynamicState = &ds;
    pi2.pRasterizationState = &rs;
    pi2.pMultisampleState = &ms;
    pi2.pDepthStencilState = &dss;
    pi2.pColorBlendState = &bs;
    pi2.layout = pipelineLayout;
    pi2.renderPass = c.render_pass;
    pi2.subpass = 0;
    vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &pi2, nullptr, &pipeline);

    vkDestroyShaderModule(c.device, vertMod, nullptr);
    vkDestroyShaderModule(c.device, fragMod, nullptr);

    if (!createShadowResources()) {
        std::cerr << "Failed to create shadow resources\n";
        return false;
    }

    if (!createShadowPipeline()) {
        std::cerr << "Failed to create shadow pipeline\n";
        return false;
    }

    VkDescriptorImageInfo shadowImgInfo{};
    shadowImgInfo.sampler = shadowSampler;
    shadowImgInfo.imageView = shadowView;
    shadowImgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet wShadow{};
    wShadow.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wShadow.dstSet = sceneSet;
    wShadow.dstBinding = 1;
    wShadow.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wShadow.descriptorCount = 1;
    wShadow.pImageInfo = &shadowImgInfo;
    vkUpdateDescriptorSets(c.device, 1, &wShadow, 0, nullptr);

    auto files = scanTextureFolder("textures");
    for (const auto& path : files) {
        texture::Texture t;
        if (texture::loadFromFile(c.physical_device, c.device, c.allocator,
                                  stagingPool, c.graphics_queue, path, t)) {
            textures.push_back(t);
            std::string name = std::filesystem::path(path).stem().string();
            textureNames.push_back(name);
        }
    }

    if (textures.empty()) {
        const char* procNames[] = {"Chess", "Grad", "Shum"};
        for (int type = 0; type < 3; ++type) {
            texture::Texture t;
            if (texture::createProcedural(c.physical_device, c.device, c.allocator,
                                          stagingPool, c.graphics_queue, type, t)) {
                textures.push_back(t);
                textureNames.push_back(procNames[type]);
            }
        }
    }

    if (textures.empty()) {
        std::cerr << "No textures available!\n";
        return false;
    }

    VkDescriptorImageInfo imgInfo{};
    imgInfo.sampler = sampler;
    imgInfo.imageView = textures[0].view;
    imgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet w2{};
    w2.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w2.dstSet = modelSet;
    w2.dstBinding = 1;
    w2.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w2.descriptorCount = 1;
    w2.pImageInfo = &imgInfo;
    vkUpdateDescriptorSets(c.device, 1, &w2, 0, nullptr);
    return true;
}

void shutdown() {
    auto& c = graphics::internal::context;
    vkQueueWaitIdle(c.graphics_queue);
    vkDestroyPipeline(c.device, pipeline, nullptr);
    vkDestroyPipeline(c.device, shadowPipeline, nullptr);
    vkDestroyPipelineLayout(c.device, pipelineLayout, nullptr);
    vkDestroyPipelineLayout(c.device, shadowPipelineLayout, nullptr);
    vkDestroyDescriptorPool(c.device, descPool, nullptr);
    vkDestroyDescriptorSetLayout(c.device, modelLayout, nullptr);
    vkDestroyDescriptorSetLayout(c.device, sceneLayout, nullptr);
    if (sampler) vkDestroySampler(c.device, sampler, nullptr);
    if (shadowSampler) vkDestroySampler(c.device, shadowSampler, nullptr);
    if (shadowView) vkDestroyImageView(c.device, shadowView, nullptr);
    if (shadowImage) vmaDestroyImage(c.allocator, shadowImage, shadowAllocation);
    for (auto& t : textures) texture::destroy(c.device, c.allocator, t);
    vmaDestroyBuffer(c.allocator, floorIndexBuffer, floorIndexAlloc);
    vmaDestroyBuffer(c.allocator, floorVertexBuffer, floorVertexAlloc);
    vmaDestroyBuffer(c.allocator, modelBuf, modelAlloc);
    vmaDestroyBuffer(c.allocator, sceneBuf, sceneAlloc);
    vmaDestroyBuffer(c.allocator, indexBuffer, indexAlloc);
    vmaDestroyBuffer(c.allocator, vertexBuffer, vertexAlloc);
    if (stagingCmd) vkFreeCommandBuffers(c.device, stagingPool, 1, &stagingCmd);
    if (stagingPool) vkDestroyCommandPool(c.device, stagingPool, nullptr);
}

void update(double time) {
    ImGuiIO& io = ImGui::GetIO();
    if (!io.WantCaptureKeyboard) {
        glm::vec3 forward(
            std::cos(glm::radians(camera.yaw)) * std::cos(glm::radians(camera.pitch)),
            std::sin(glm::radians(camera.pitch)),
            std::sin(glm::radians(camera.yaw)) * std::cos(glm::radians(camera.pitch))
        );
        forward = glm::normalize(forward);
        glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0,1,0)));
        float speed = 3.0f;
        if (io.KeyShift) speed *= 3.0f;
        float dt = 1.0f / 60.0f;
        if (ImGui::IsKeyDown(ImGuiKey_W)) camera.position += forward * speed * dt;
        if (ImGui::IsKeyDown(ImGuiKey_S)) camera.position -= forward * speed * dt;
        if (ImGui::IsKeyDown(ImGuiKey_D)) camera.position += right * speed * dt;
        if (ImGui::IsKeyDown(ImGuiKey_A)) camera.position -= right * speed * dt;
        if (ImGui::IsKeyDown(ImGuiKey_E)) camera.position.y += speed * dt;
        if (ImGui::IsKeyDown(ImGuiKey_Q)) camera.position.y -= speed * dt;
    }
    if (!io.WantCaptureMouse) {
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f)) {
            camera.yaw += io.MouseDelta.x * 0.3f;
            camera.pitch = glm::clamp(camera.pitch - io.MouseDelta.y * 0.3f, -89.0f, 89.0f);
        }
        if (io.MouseWheel != 0.0f) {
            glm::vec3 forward(
                std::cos(glm::radians(camera.yaw)) * std::cos(glm::radians(camera.pitch)),
                std::sin(glm::radians(camera.pitch)),
                std::sin(glm::radians(camera.yaw)) * std::cos(glm::radians(camera.pitch))
            );
            camera.position += forward * io.MouseWheel * 0.5f;
        }
    }

    glm::vec3 forward(
        std::cos(glm::radians(camera.yaw)) * std::cos(glm::radians(camera.pitch)),
        std::sin(glm::radians(camera.pitch)),
        std::sin(glm::radians(camera.yaw)) * std::cos(glm::radians(camera.pitch))
    );
    glm::mat4 view = glm::lookAt(camera.position, camera.position + forward, glm::vec3(0,1,0));
    float aspect = (float)graphics::internal::context.swapchain_extent.width /
                   (float)graphics::internal::context.swapchain_extent.height;
    glm::mat4 proj = glm::perspective(glm::radians(camera.fov), aspect, 0.1f, 100.0f);
    proj[1][1] *= -1.0f;

    SceneData sd{};
    sd.view = view; sd.proj = proj;
    sd.cameraPos = glm::vec4(camera.position, 1.0f);
    sd.ambientColorIntensity = glm::vec4(ambientColor, ambientIntensity);
    sd.lightDirectionIntensity = glm::vec4(glm::normalize(light.direction), light.intensity);
    sd.lightColor = glm::vec4(light.color, 1.0f);
    void* data;
    vmaMapMemory(graphics::internal::context.allocator, sceneAlloc, &data);
    memcpy(data, &sd, sizeof(sd));
    vmaUnmapMemory(graphics::internal::context.allocator, sceneAlloc);

    ModelData md{};
    md.model = glm::mat4(1.0f);
    md.albedo = glm::vec4(material.albedo, 1.0f);
    md.specularShininess = glm::vec4(material.specularColor, material.shininess);
    vmaMapMemory(graphics::internal::context.allocator, modelAlloc, &data);
    memcpy(data, &md, sizeof(md));
    vmaUnmapMemory(graphics::internal::context.allocator, modelAlloc);

    ImGui::Begin("Camera");
    ImGui::SliderFloat3("Position", &camera.position.x, -10.0f, 10.0f);
    ImGui::SliderFloat("Yaw", &camera.yaw, -180.0f, 180.0f);
    ImGui::SliderFloat("Pitch", &camera.pitch, -89.0f, 89.0f);
    ImGui::SliderFloat("FOV", &camera.fov, 1.0f, 120.0f);
    ImGui::TextDisabled("WASD - moving, QE - up/down");
    ImGui::TextDisabled("LMB - rotate, wheel - zoom, Shift - speed");
    ImGui::End();

    ImGui::Begin("Light");
    ImGui::SliderFloat3("Direction", &light.direction.x, -1.0f, 1.0f);
    ImGui::ColorEdit3("Color", &light.color.x);
    ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 5.0f);
    ImGui::End();

    ImGui::Begin("Shadows");
    ImGui::Checkbox("Enable Shadows", &enableShadows);
    ImGui::SliderFloat("Ortho Size", &shadowOrthoSize, 5.0f, 30.0f);
    ImGui::SliderFloat("Depth Bias", &shadowDepthBias, 0.0f, 0.02f);
    ImGui::End();

    ImGui::Begin("Material");
    ImGui::ColorEdit3("Albedo", &material.albedo.x);
    ImGui::ColorEdit3("Specular", &material.specularColor.x);
    ImGui::SliderFloat("Shininess", &material.shininess, 1.0f, 256.0f);

    {
        std::vector<const char*> names;
        names.reserve(textureNames.size());
        for (const auto& n : textureNames) names.push_back(n.c_str());

        if (ImGui::BeginCombo("Texture", names[currentTexture])) {
            for (int i = 0; i < (int)names.size(); ++i) {
                bool selected = (i == currentTexture);
                if (ImGui::Selectable(names[i], selected)) {
                    currentTexture = i;
                    VkDescriptorImageInfo imgInfo{};
                    imgInfo.sampler = sampler;
                    imgInfo.imageView = textures[currentTexture].view;
                    imgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    VkWriteDescriptorSet w{};
                    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    w.dstSet = modelSet;
                    w.dstBinding = 1;
                    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    w.descriptorCount = 1;
                    w.pImageInfo = &imgInfo;
                    vkUpdateDescriptorSets(graphics::internal::context.device, 1, &w, 0, nullptr);
                }
                if (selected) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }

        if (ImGui::Button("Check textures/")) {
            auto& c = graphics::internal::context;
            vkQueueWaitIdle(c.graphics_queue);
            VkCommandPool tempPool;
            VkCommandBuffer tempCmd;
            VkCommandPoolCreateInfo pi{};
            pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pi.queueFamilyIndex = c.graphics_queue_index;
            vkCreateCommandPool(c.device, &pi, nullptr, &tempPool);
            VkCommandBufferAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandPool = tempPool;
            ai.commandBufferCount = 1;
            vkAllocateCommandBuffers(c.device, &ai, &tempCmd);

            for (auto& t : textures) texture::destroy(c.device, c.allocator, t);
            textures.clear();
            textureNames.clear();
            auto newFiles = scanTextureFolder("textures");
            for (const auto& path : newFiles) {
                texture::Texture t;
                if (texture::loadFromFile(c.physical_device, c.device, c.allocator,
                                          tempPool, c.graphics_queue, path, t)) {
                    textures.push_back(t);
                    textureNames.push_back(std::filesystem::path(path).stem().string());
                }
            }
            if (textures.empty()) {
                const char* procNames[] = {"Chess", "Grad", "Shum"};
                for (int type = 0; type < 3; ++type) {
                    texture::Texture t;
                    if (texture::createProcedural(c.physical_device, c.device, c.allocator,
                                                  tempPool, c.graphics_queue, type, t)) {
                        textures.push_back(t);
                        textureNames.push_back(procNames[type]);
                    }
                }
            }
            currentTexture = 0;
            VkDescriptorImageInfo imgInfo{};
            imgInfo.sampler = sampler;
            imgInfo.imageView = textures[0].view;
            imgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = modelSet;
            w.dstBinding = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.descriptorCount = 1;
            w.pImageInfo = &imgInfo;
            vkUpdateDescriptorSets(c.device, 1, &w, 0, nullptr);

            vkFreeCommandBuffers(c.device, tempPool, 1, &tempCmd);
            vkDestroyCommandPool(c.device, tempPool, nullptr);
        }
    }
    ImGui::End();

    ImGui::Begin("Ambient");
    ImGui::ColorEdit3("Color", &ambientColor.x);
    ImGui::SliderFloat("Intensity", &ambientIntensity, 0.0f, 1.0f);
    ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
    auto& c = graphics::internal::context;
    VkCommandBuffer cmd = fd.command_buffer;

    glm::vec3 lightDir = glm::normalize(light.direction);
    glm::vec3 center = glm::vec3(0.0f, 0.0f, 0.0f);
    glm::vec3 lightPos = center - lightDir * 20.0f;
    
    glm::vec3 up = glm::vec3(0, 1, 0);
    if (std::fabs(lightDir.y) > 0.99f) {
        up = glm::vec3(0, 0, 1);
    }
    glm::mat4 lightView = glm::lookAt(lightPos, center, up);
    float halfSize = shadowOrthoSize * 0.5f;
    glm::mat4 lightProj = glm::ortho(-halfSize, halfSize, -halfSize, halfSize, 0.1f, 50.0f);
    glm::mat4 lightViewProj = lightProj * lightView;

    PushConstants pc{};
    pc.lightViewProj = lightViewProj;
    pc.shadowBias = shadowDepthBias;
    pc.shadowEnabled = enableShadows ? 1.0f : 0.0f;

    VkImageMemoryBarrier toDepth{};
    toDepth.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toDepth.oldLayout = shadowInitialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                          : VK_IMAGE_LAYOUT_UNDEFINED;
    toDepth.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toDepth.srcAccessMask = shadowInitialized ? VK_ACCESS_SHADER_READ_BIT : 0;
    toDepth.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    toDepth.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDepth.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDepth.image = shadowImage;
    toDepth.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};

    vkCmdPipelineBarrier(cmd,
        shadowInitialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toDepth);

    VkRenderingAttachmentInfo depthAttachment{};
    depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depthAttachment.imageView = shadowView;
    depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depthAttachment.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    renderingInfo.renderArea = {{0, 0}, {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE}};
    renderingInfo.layerCount = 1;
    renderingInfo.colorAttachmentCount = 0;
    renderingInfo.pDepthAttachment = &depthAttachment;

    vkCmdBeginRendering(cmd, &renderingInfo);

    VkViewport shadowVp{};
    shadowVp.width = (float)SHADOW_MAP_SIZE;
    shadowVp.height = (float)SHADOW_MAP_SIZE;
    shadowVp.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &shadowVp);

    VkRect2D shadowSc{};
    shadowSc.extent = {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE};
    vkCmdSetScissor(cmd, 0, 1, &shadowSc);

    vkCmdSetDepthBias(cmd, shadowDepthBias * 1000.0f, 0.0f, shadowDepthBias);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);

    uint32_t dynamicOffset = 0;
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipelineLayout,
                            0, 1, &modelSet, 1, &dynamicOffset);

    vkCmdPushConstants(cmd, shadowPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);

    VkDeviceSize offset = 0;

    vkCmdBindVertexBuffers(cmd, 0, 1, &vertexBuffer, &offset);
    vkCmdBindIndexBuffer(cmd, indexBuffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cmd, 108, 1, 0, 0, 0);

    vkCmdBindVertexBuffers(cmd, 0, 1, &floorVertexBuffer, &offset);
    vkCmdBindIndexBuffer(cmd, floorIndexBuffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cmd, floorIndexCount, 1, 0, 0, 0);

    vkCmdEndRendering(cmd);
    shadowInitialized = true;

    VkImageMemoryBarrier toShader{};
    toShader.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toShader.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toShader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toShader.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    toShader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    toShader.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShader.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShader.image = shadowImage;
    toShader.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};

    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &toShader);

    VkClearValue clear[2]{};
    clear[0].color = {{0.1f, 0.1f, 0.15f, 1.0f}};
    clear[1].depthStencil = {1.0f, 0};

    VkRenderPassBeginInfo rp{};
    rp.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp.renderPass = c.render_pass;
    rp.framebuffer = fd.framebuffer;
    rp.renderArea.extent = c.swapchain_extent;
    rp.clearValueCount = 2;
    rp.pClearValues = clear;

    vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

    VkViewport vp{};
    vp.width = (float)c.swapchain_extent.width;
    vp.height = (float)c.swapchain_extent.height;
    vp.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &vp);

    VkRect2D sc{};
    sc.extent = c.swapchain_extent;
    vkCmdSetScissor(cmd, 0, 1, &sc);

    VkDescriptorSet sets[2] = { sceneSet, modelSet };
    uint32_t dynOff = 0;
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                            0, 2, sets, 1, &dynOff);

    vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0, sizeof(pc), &pc);

    vkCmdBindVertexBuffers(cmd, 0, 1, &floorVertexBuffer, &offset);
    vkCmdBindIndexBuffer(cmd, floorIndexBuffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cmd, floorIndexCount, 1, 0, 0, 0);

    vkCmdBindVertexBuffers(cmd, 0, 1, &vertexBuffer, &offset);
    vkCmdBindIndexBuffer(cmd, indexBuffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cmd, 108, 1, 0, 0, 0);

    vkCmdEndRenderPass(cmd);
}

} // namespace application