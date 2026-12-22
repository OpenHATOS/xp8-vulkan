#version 450
layout(push_constant) uniform Color {
    vec4 rgba;
} push_data;
layout(location=0) out vec4 out_color;
void main() {
    out_color = push_data.rgba;
}
