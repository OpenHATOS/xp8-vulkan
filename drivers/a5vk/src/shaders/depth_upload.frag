#version 450
layout(set = 0, binding = 0, std140) uniform Params {
    float ox;
    float oy;
    float inv_w;
    float inv_h;
} params;
layout(set = 0, binding = 1) uniform sampler2D u_src;
void main() {
    vec2 uv = (gl_FragCoord.xy - vec2(params.ox, params.oy)) * vec2(params.inv_w, params.inv_h);
    gl_FragDepth = textureLod(u_src, uv, 0.0).r;
}
