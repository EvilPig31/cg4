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

layout(set = 1, binding = 1) uniform sampler2D albedoTexture;

layout(location = 0) in vec3 fragNormal;
layout(location = 1) in vec3 fragPosition;
layout(location = 2) in vec2 fragUV;
layout(location = 0) out vec4 outColor;

void main() {
    vec3 normal = normalize(fragNormal);
    vec3 viewDir = normalize(scene.cameraPos.xyz - fragPosition);
    vec3 lightDir = normalize(-scene.lightDirectionIntensity.xyz);

    // Читаем текстуру и умножаем на albedo из интерфейса (как оттенок)
    vec3 texColor = texture(albedoTexture, fragUV).rgb;
    vec3 baseColor = texColor * model.albedo.xyz;

    // Ambient
    vec3 ambient = scene.ambientColorIntensity.xyz * scene.ambientColorIntensity.w * baseColor;

    // Diffuse (Lambert)
    float diff = max(dot(normal, lightDir), 0.0);
    vec3 diffuse = diff * scene.lightColor.xyz * scene.lightDirectionIntensity.w * baseColor;

    // Specular (Blinn-Phong)
    vec3 halfDir = normalize(lightDir + viewDir);
    float spec = pow(max(dot(normal, halfDir), 0.0), model.specularShininess.w);
    vec3 specular = spec * scene.lightColor.xyz * scene.lightDirectionIntensity.w * model.specularShininess.xyz;

    vec3 result = ambient + diffuse + specular;
    outColor = vec4(result, 1.0);
}