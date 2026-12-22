#version 450
layout(set=0,binding=0) uniform sampler2DArrayShadow tex;
layout(location=0) in vec3 uv_layer;
layout(location=0) out vec4 color;
void main() {
    color = vec4(texture(tex, vec4(uv_layer, 0.25)));
}
