/* SPDX-License-Identifier: MIT */
#ifndef A5VK_COMPILER_H
#define A5VK_COMPILER_H

#include <stddef.h>
#include <stdint.h>

#define A5VK_COMPILER_ABI_VERSION 9
/* Reserved synthetic binding for the per-command push-constant UBO. */
#define A5VK_PUSH_CONSTANT_SET UINT32_MAX
#define A5VK_PUSH_CONSTANT_BINDING UINT32_MAX
/* The push-constant UBO starts with the push constants. In graphics stages the
 * byte sizes of the storage buffers follow, one word for each buffer. */
#define A5VK_PUSH_CONSTANT_BYTES 128
/* Graphics stages read storage buffers through these UBO slots. */
#define A5VK_GRAPHICS_SSBO_BASE 17
#define A5VK_GRAPHICS_SSBO_COUNT 8
/* This binding has the slot of the push-constant UBO. It is present when the
 * pipeline is for a multiview subpass. The view index is behind the sizes. */
#define A5VK_VIEW_INDEX_BINDING (UINT32_MAX - 1)
#define A5VK_VIEW_INDEX_OFFSET (A5VK_PUSH_CONSTANT_BYTES + 4 * A5VK_GRAPHICS_SSBO_COUNT)

enum a5vk_stage {
    A5VK_STAGE_VERTEX = 0,
    A5VK_STAGE_FRAGMENT = 1,
    A5VK_STAGE_COMPUTE = 2,
};

enum a5vk_binding_kind {
    A5VK_BINDING_UBO = 0,
    A5VK_BINDING_SSBO = 1,
    A5VK_BINDING_SAMPLED_IMAGE = 2,
    A5VK_BINDING_STORAGE_IMAGE = 3,
    A5VK_BINDING_SAMPLER = 4,
    A5VK_BINDING_COMBINED_IMAGE_SAMPLER = 5,
};

struct a5vk_binding_map {
    uint32_t set;
    uint32_t binding;
    uint32_t flat_slot;
    uint32_t kind;
    uint32_t sampler_slot;
};

struct a5vk_compile_request {
    uint32_t abi_version;
    const uint8_t *spirv;
    size_t spirv_size;
    uint32_t stage;
    const struct a5vk_binding_map *bindings;
    uint32_t binding_count;
    /* Four words per entry: constant ID, byte size, low word, high word. */
    const uint32_t *spec_constants;
    uint32_t spec_constant_count; /* Number of words in spec_constants. */
    const char *entry_point;
    uint32_t robust_buffer_access; /* Keep each access in its descriptor. */
};

#define A5VK_MAX_UBO_RANGES 16
#define A5VK_MAX_UBO_EXTENTS 17
#define A5VK_MAX_SHADER_INPUTS 32
#define A5VK_MAX_SHADER_OUTPUTS 32
#define A5VK_MAX_STORAGE_IMAGES 4

struct a5vk_storage_image_state {
    uint32_t dims_offset_vec4;
    uint32_t dims_size_vec4;
    uint32_t dims_mask;
    uint32_t dims_offsets[A5VK_MAX_STORAGE_IMAGES]; /* dword offsets within the block */
    uint32_t texture_mask;
    uint32_t texture_slots[A5VK_MAX_STORAGE_IMAGES];
};

struct a5vk_shader_input {
    uint32_t slot;
    uint32_t regid;
    uint32_t compmask;
    uint32_t inloc;
    uint32_t flags;
};

struct a5vk_ubo_range {
    uint32_t block;
    uint32_t offset_bytes;
    uint32_t start_bytes;
    uint32_t size_bytes;
};

struct a5vk_shader_output {
    uint32_t slot;
    uint32_t regid;
    uint32_t flags;
};

struct a5vk_compiled_shader {
    uint32_t abi_version;
    uint32_t *code;
    uint32_t code_dwords;
    uint32_t workgroup_size[3];
    uint32_t workgroup_size_variable;
    uint32_t const_base_vec4;
    uint32_t const_count;
    uint32_t *const_values;
    uint32_t constlen;       /* ir3 vec4 units */
    uint32_t instrlen;       /* ir3 instruction groups */
    uint32_t max_reg;
    uint32_t max_half_reg;
    uint32_t double_threadsize;
    uint32_t branchstack;
    uint32_t local_invocation_regid;
    uint32_t workgroup_regid;
    uint32_t num_ssbos;
    uint32_t num_samplers;
    uint32_t num_textures;
    uint32_t has_ssbo;
    uint32_t bindless_ibo;
    uint32_t pvtmem_size;
    uint32_t shared_size;
    uint32_t info_size;
    uint32_t info_constant_data_offset;
    uint32_t info_sizedwords;
    uint32_t num_driver_params;
    uint32_t driver_params_offset_vec4;
    uint32_t driver_params_size_vec4;
    uint32_t subgroup_size;
    uint32_t num_ubos;
    uint32_t ubo_ptrs_offset_vec4;
    uint32_t ubo_ptrs_size_vec4;
    int32_t consts_ubo_idx;
    uint32_t num_ubo_ranges;
    struct a5vk_ubo_range ubo_ranges[A5VK_MAX_UBO_RANGES];
    uint32_t pos_regid;
    uint32_t psize_regid;
    uint32_t color0_regid;
    uint32_t vertex_id_regid;
    uint32_t color0_mrt;
    uint32_t writes_pos;
    uint32_t writes_psize;
    uint32_t frag_face;
    uint32_t fragcoord_compmask;
    uint32_t need_pixlod;
    uint32_t no_earlyz;
    uint32_t has_kill;
    uint32_t total_in;
    uint32_t inputs_count;
    struct a5vk_shader_input inputs[A5VK_MAX_SHADER_INPUTS];
    uint32_t outputs_count;
    struct a5vk_shader_output outputs[A5VK_MAX_SHADER_OUTPUTS];
    struct a5vk_storage_image_state images;
    /* With robust buffer access: the shader reads no byte of an application
     * UBO at or after this offset. Zero for the other slots. */
    uint32_t ubo_extents[A5VK_MAX_UBO_EXTENTS];
    /* The texture and sampler slots that the shader uses, one bit each. The
     * other slots below num_textures and num_samplers can have no descriptor. */
    uint32_t texture_slots_used;
    uint32_t sampler_slots_used;
    /* The same for the storage buffers of a compute shader. */
    uint32_t ssbo_slots_used;
};

/* Returns 0 on success, negative on failure.  The caller owns the returned
 * shader and releases it with a5vk_free_compiled_shader(). */
int a5vk_compile_spirv(const struct a5vk_compile_request *request,
                       struct a5vk_compiled_shader *out);
void a5vk_free_compiled_shader(struct a5vk_compiled_shader *shader);
const char *a5vk_compiler_version(void);
int a5vk_decode_bc_texel(uint32_t format, const uint8_t *block,
                         size_t size, uint32_t x, uint32_t y, float *rgba);

#endif
