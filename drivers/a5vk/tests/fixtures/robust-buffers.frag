#version 450
// Dynamic offsets into a uniform and a read-only storage buffer.
layout(set = 0, binding = 0) uniform Input { vec4 values[8]; vec4 last; };
layout(set = 0, binding = 1) readonly buffer Data { vec4 colors[]; };
layout(location = 0) out vec4 color;
void main() {
    int index = int(gl_FragCoord.x);
    color = values[index] + last + colors[index];
}
