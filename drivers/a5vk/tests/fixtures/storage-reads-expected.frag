#version 450
#extension GL_EXT_samplerless_texture_functions : require
layout(set = 0, binding = 0) uniform texture2D plane;
layout(set = 0, binding = 1) uniform utexture2DArray layers;
layout(set = 0, binding = 2) uniform texture3D volume;
layout(set = 0, binding = 3) uniform textureBuffer texels;
layout(location = 0) flat in ivec4 at;
layout(location = 0) out vec4 color;
void main() {
    color = texelFetch(plane, at.xy, 0) + vec4(texelFetch(layers, at.xyz, 0)) + texelFetch(volume, at.xyz, 0)
        + texelFetch(texels, at.w) + vec4(textureSize(plane, 0), textureSize(layers, 0).z, textureSize(texels));
}
