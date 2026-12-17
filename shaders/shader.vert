#version 450

layout(std140, set = 0, binding = 0) uniform SceneData {
    mat4 view;
    mat4 proj;
    vec4 cameraPos;
    vec4 ambientColorIntensity;
    vec4 lightDirectionIntensity;
    vec4 lightColor;
} scene;

layout(std140, set = 1, binding = 0) uniform ModelData {
    mat4 model;
    vec4 albedo;
    vec4 specularShininess;
} model;

layout(push_constant) uniform PushConstants {
    mat4 lightViewProj;
    float shadowBias;
    float shadowEnabled;
    float padding[2];
} pc;

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(location = 0) out vec3 fragNormal;
layout(location = 1) out vec3 fragPosition;
layout(location = 2) out vec2 fragUV;

void main() {
    vec4 worldPos = model.model * vec4(inPosition, 1.0);
    fragPosition = worldPos.xyz;
    fragNormal = mat3(model.model) * inNormal;
    fragUV = inUV;
    gl_Position = scene.proj * scene.view * worldPos;
}