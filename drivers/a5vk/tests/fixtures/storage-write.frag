#version 450
layout(set = 0, binding = 0, rgba8) uniform writeonly image2D plane;
layout(location = 0) out vec4 color;
void main() {
    imageStore(plane, ivec2(gl_FragCoord.xy), vec4(1.0));
    color = vec4(1.0);
}
