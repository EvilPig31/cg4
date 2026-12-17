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
layout(set = 0, binding = 1) uniform sampler2DShadow shadowMap;

layout(push_constant) uniform PushConstants {
    mat4 lightViewProj;
    float shadowBias;
    float shadowEnabled;
    float padding[2];
} pc;

layout(location = 0) in vec3 fragNormal;
layout(location = 1) in vec3 fragPosition;
layout(location = 2) in vec2 fragUV;
layout(location = 0) out vec4 outColor;

float calculateShadow() {
    if (pc.shadowEnabled < 0.5) return 1.0;
    
    vec4 fragLightSpace = pc.lightViewProj * vec4(fragPosition, 1.0);
    vec3 projCoords = fragLightSpace.xyz / fragLightSpace.w;
    
    if (projCoords.x < -1.0 || projCoords.x > 1.0 || 
        projCoords.y < -1.0 || projCoords.y > 1.0 ||
        projCoords.z < 0.0 || projCoords.z > 1.0) {
        return 1.0;
    }
    
    projCoords.x = projCoords.x * 0.5 + 0.5;
    projCoords.y = projCoords.y * 0.5 + 0.5;
    
    float shadow = texture(shadowMap, vec3(projCoords.xy, projCoords.z - pc.shadowBias));
    return shadow;
}

void main() {
    vec3 normal = normalize(fragNormal);
    vec3 viewDir = normalize(scene.cameraPos.xyz - fragPosition);
    vec3 lightDir = normalize(-scene.lightDirectionIntensity.xyz);

    vec3 texColor = texture(albedoTexture, fragUV).rgb;
    vec3 baseColor = texColor * model.albedo.xyz;

    vec3 ambient = scene.ambientColorIntensity.xyz * scene.ambientColorIntensity.w * baseColor;

    float diff = max(dot(normal, lightDir), 0.0);
    vec3 diffuse = diff * scene.lightColor.xyz * scene.lightDirectionIntensity.w * baseColor;

    vec3 halfDir = normalize(lightDir + viewDir);
    float spec = pow(max(dot(normal, halfDir), 0.0), model.specularShininess.w);
    vec3 specular = spec * scene.lightColor.xyz * scene.lightDirectionIntensity.w * model.specularShininess.xyz;

    float shadow = calculateShadow();
    vec3 result = ambient + (diffuse + specular) * shadow;
    outColor = vec4(result, 1.0);
}