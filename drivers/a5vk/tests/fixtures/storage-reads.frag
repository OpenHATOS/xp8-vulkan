#version 450
layout(set = 0, binding = 0, rgba8) uniform readonly image2D plane;
layout(set = 0, binding = 1, rgba8ui) uniform readonly uimage2DArray layers;
layout(set = 0, binding = 2, r32f) uniform readonly image3D volume;
layout(set = 0, binding = 3, r32f) uniform readonly imageBuffer texels;
layout(location = 0) flat in ivec4 at;
layout(location = 0) out vec4 color;
void main() {
    color = imageLoad(plane, at.xy) + vec4(imageLoad(layers, at.xyz)) + imageLoad(volume, at.xyz)
        + imageLoad(texels, at.w) + vec4(imageSize(plane), imageSize(layers).z, imageSize(texels));
}
