#version 450
// Fragment stage: a read-only SSBO at its own dynamic offset (different from
// the vertex stage's) supplies a branch flag, a UBO index and the green value.
// The palette UBO is a separate buffer, read under the flag and indexed by the
// SSBO value:
//   R = flag != 0 ? palette[idx].r : 0.5   (UBO read, dynamic index, branch)
//   G = fs_data.sel.g                      (fragment SSBO read)
//   B = v_tint.b                           (vertex SSBO read)
// Every read is a distinct channel, so a failure names the missing read.
layout(set = 0, binding = 1, std430) readonly buffer FsData {
    uvec4 ctl;   // x = enable, y = palette index
    vec4 sel;
} fs_data;
layout(set = 0, binding = 2, std140) uniform Palette {
    vec4 colors[4];
} pal;
layout(location = 0) in vec4 v_tint;
layout(location = 0) out vec4 out_color;
void main() {
    float r = 0.5;
    if (fs_data.ctl.x != 0u) {
        r = pal.colors[fs_data.ctl.y].r;
    }
    out_color = vec4(r, fs_data.sel.g, v_tint.b, 1.0);
}
