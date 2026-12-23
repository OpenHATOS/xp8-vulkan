/* SPDX-License-Identifier: MIT
 *
 * A5xx shader compiler bridge.  This is deliberately a small C wrapper around
 * the pinned Mesa 26.3.1 NIR/ir3 compiler.  It owns no Vulkan objects and
 * exposes no Mesa ABI to the Rust ICD.
 */
#include "a5vk_compiler.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_format_convert.h"
#include "util/format/u_format.h"
#include "compiler/shader_enums.h"
#include "compiler/spirv/nir_spirv.h"
#include "common/freedreno_dev_info.h"
#include "ir3/ir3_compiler.h"
#include "ir3/ir3_nir.h"
#include "ir3/ir3_shader.h"

struct compile_slot {
    uint32_t set;
    uint32_t binding;
    uint32_t slot;
    uint32_t kind;
    uint32_t sampler_slot;
};

struct lower_ctx {
    const struct compile_slot *slots;
    uint32_t count;
};

static struct ir3_compiler *compiler;
static pthread_once_t compiler_once = PTHREAD_ONCE_INIT;
static int compiler_status;

static void init_compiler(void)
{
    glsl_type_singleton_init_or_ref();
    struct fd_dev_id id = { .gpu_id = 508 };
    const struct fd_dev_info *info = fd_dev_info_raw(&id);
    if (!info) {
        compiler_status = -1;
        return;
    }
    struct ir3_compiler_options options = {
        .disable_cache = true,
    };
    compiler = ir3_compiler_create(NULL, &id, info, &options);
    /* Mesa sets this only for generation 6 and later. Without it, a shader
     * that reads gl_DeviceIndex stops the process. */
    if (compiler) {
        compiler->nir_options.lower_device_index_to_zero = true;
        /* Mesa sets 512 before generation 6. On the Adreno 508, constants
         * after vector 255 replace the first ones, for example the workgroup
         * offsets. The shader then writes to wrong addresses. */
        compiler->max_const_compute = 256;
    }
    compiler_status = compiler ? 0 : -1;
}

static bool find_slot(const struct lower_ctx *ctx, unsigned set,
                      unsigned binding, uint32_t *slot, uint32_t *kind,
                      uint32_t *sampler_slot)
{
    for (uint32_t i = 0; i < ctx->count; i++) {
        if (ctx->slots[i].set == set && ctx->slots[i].binding == binding) {
            *slot = ctx->slots[i].slot;
            if (kind)
                *kind = ctx->slots[i].kind;
            if (sampler_slot)
                *sampler_slot = ctx->slots[i].sampler_slot;
            return true;
        }
    }
    return false;
}

/* Find the variable of a descriptor deref and the position in its array.
 * Vulkan permits one array level. The driver does not report dynamic
 * indexing, so an index that is not constant is an error. */
static nir_variable *descriptor_variable(nir_deref_instr *deref, uint32_t *element)
{
    *element = 0;
    if (deref && deref->deref_type == nir_deref_type_array) {
        nir_deref_instr *array = nir_deref_instr_parent(deref);
        if (!array || !nir_src_is_const(deref->arr.index) ||
            nir_src_as_uint(deref->arr.index) >= glsl_get_length(array->type))
            return NULL;
        *element = nir_src_as_uint(deref->arr.index);
        deref = array;
    }
    return deref && deref->deref_type == nir_deref_type_var ? deref->var : NULL;
}

/* A5xx has no bindless texture descriptor registers.  Resolve Vulkan's
 * separate texture/sampler derefs to fixed per-stage hardware table slots,
 * which ir3 then encodes as S2EN immediates. */
struct tex_lower_ctx {
    const struct lower_ctx *bindings;
    uint32_t num_textures;
    uint32_t num_samplers;
    uint32_t textures_used;
    uint32_t samplers_used;
};

static void use_slot(uint32_t *count, uint32_t *used, uint32_t slot)
{
    *count = MAX2(*count, slot + 1);
    if (slot < 32)
        *used |= 1u << slot;
}

static bool lower_tex_slot(const struct tex_lower_ctx *ctx, nir_deref_instr *deref,
                           bool sampler, bool *is_combined,
                           uint32_t *slot, uint32_t *paired)
{
    uint32_t flat = 0, kind = 0, samp = 0, element = 0;
    nir_variable *var = descriptor_variable(deref, &element);
    if (!var || !find_slot(ctx->bindings, var->data.descriptor_set,
                           var->data.binding, &flat, &kind, &samp))
        return false;
    flat += element;
    samp += element;
    if (is_combined)
        *is_combined = (kind == A5VK_BINDING_COMBINED_IMAGE_SAMPLER);
    if (sampler) {
        if (kind == A5VK_BINDING_SAMPLER) {
            *slot = flat;
            return true;
        }
        if (kind == A5VK_BINDING_COMBINED_IMAGE_SAMPLER) {
            *slot = samp;
            *paired = flat;
            return true;
        }
    } else {
        if (kind == A5VK_BINDING_SAMPLED_IMAGE ||
            kind == A5VK_BINDING_STORAGE_IMAGE ||
            kind == A5VK_BINDING_COMBINED_IMAGE_SAMPLER) {
            *slot = flat;
            *paired = samp;
            return true;
        }
    }
    return false;
}

static bool lower_tex_derefs(nir_builder *b, nir_instr *instr, void *data)
{
    (void)b;
    struct tex_lower_ctx *ctx = data;
    if (instr->type != nir_instr_type_tex)
        return false;
    nir_tex_instr *tex = nir_instr_as_tex(instr);
    bool progress = false;
    bool have_texture = false, have_sampler = false;
    bool texture_combined = false;
    uint32_t combined_sampler = 0;

    int idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
    if (idx >= 0) {
        nir_deref_instr *deref = nir_src_as_deref(tex->src[idx].src);
        uint32_t slot = 0;
        if (lower_tex_slot(ctx, deref, false, &texture_combined, &slot,
                           &combined_sampler)) {
            tex->texture_index = slot;
            use_slot(&ctx->num_textures, &ctx->textures_used, slot);
            nir_tex_instr_remove_src(tex, idx);
            have_texture = true;
            progress = true;
        }
    }
    idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
    if (idx >= 0) {
        nir_deref_instr *deref = nir_src_as_deref(tex->src[idx].src);
        bool sampler_combined = false;
        uint32_t slot = 0, tex_slot = 0;
        if (lower_tex_slot(ctx, deref, true, &sampler_combined, &slot,
                           &tex_slot)) {
            tex->sampler_index = slot;
            use_slot(&ctx->num_samplers, &ctx->samplers_used, slot);
            if (sampler_combined && !have_texture) {
                tex->texture_index = tex_slot;
                use_slot(&ctx->num_textures, &ctx->textures_used, tex_slot);
            }
            nir_tex_instr_remove_src(tex, idx);
            have_sampler = true;
            progress = true;
        }
    }
    /* A combined-image-sampler variable used as a bare texture deref still
     * needs a sampler table slot. */
    if (have_texture && !have_sampler && texture_combined) {
        tex->sampler_index = combined_sampler;
        use_slot(&ctx->num_samplers, &ctx->samplers_used, combined_sampler);
        progress = true;
    }
    return progress;
}

/* The ICD snapshots the stage's push constants and exposes them as a
 * synthetic UBO. IR3 can prefetch constant ranges or use a GPU pointer
 * for dynamically indexed loads, with its normal UBO allocation pass. */
static bool lower_push_constant(nir_builder *b, nir_instr *instr, void *data)
{
    const struct lower_ctx *ctx = data;
    if (instr->type != nir_instr_type_intrinsic)
        return false;
    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
    if (intr->intrinsic != nir_intrinsic_load_push_constant)
        return false;
    uint32_t slot = 0, kind = 0;
    if (!find_slot(ctx, A5VK_PUSH_CONSTANT_SET, A5VK_PUSH_CONSTANT_BINDING,
                   &slot, &kind, NULL) || kind != A5VK_BINDING_UBO || slot > 16)
        return false;
    b->cursor = nir_before_instr(instr);
    unsigned base = nir_intrinsic_base(intr);
    nir_def *offset = nir_iadd_imm(b, intr->src[0].ssa, base);
    nir_def *load = nir_load_ubo(b, intr->def.num_components, intr->def.bit_size,
                                nir_imm_int(b, slot), offset,
                                .align_mul = nir_intrinsic_align_mul(intr),
                                .align_offset = nir_intrinsic_align_offset(intr),
                                .range_base = base, .range = nir_intrinsic_range(intr));
    b->shader->info.num_ubos = MAX2(b->shader->info.num_ubos, slot + 1);
    nir_def_replace(&intr->def, load);
    return true;
}

static bool lower_vulkan_resource(nir_builder *b, nir_instr *instr, void *data)
{
    const struct lower_ctx *ctx = data;
    if (instr->type != nir_instr_type_intrinsic)
        return false;
    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
    if (intr->intrinsic != nir_intrinsic_load_vulkan_descriptor)
        return false;

    nir_def *src = intr->src[0].ssa;
    if (!nir_def_is_intrinsic(src))
        return false;
    nir_intrinsic_instr *idx = nir_def_as_intrinsic(src);
    if (idx->intrinsic != nir_intrinsic_vulkan_resource_index)
        return false;

    unsigned set = nir_intrinsic_desc_set(idx);
    unsigned binding = nir_intrinsic_binding(idx);
    uint32_t slot = 0, kind = 0;
    if (!find_slot(ctx, set, binding, &slot, &kind, NULL))
        return false;
    if (kind != A5VK_BINDING_UBO && kind != A5VK_BINDING_SSBO)
        return false;

    /* Descriptor array elements occupy consecutive bindful slots. Dynamic
     * indexing is not advertised by the ICD, so unresolved indices must
     * never silently select element zero. */
    if (!nir_src_is_const(idx->src[0]))
        return false;
    unsigned element = nir_src_as_uint(idx->src[0]);
    if (element > UINT32_MAX - slot)
        return false;
    slot += element;
    /* Graphics reserves UBO slots 17..24 for read-only SSBO pointers.
     * Slot 16 remains available for the stage's push constants. */
    unsigned limit = kind == A5VK_BINDING_UBO ?
        (b->shader->info.stage == MESA_SHADER_COMPUTE ? 16 : 25) : 8;
    if (slot >= limit)
        return false;
    if (kind == A5VK_BINDING_UBO)
        b->shader->info.num_ubos = MAX2(b->shader->info.num_ubos, slot + 1);
    else
        b->shader->info.num_ssbos = MAX2(b->shader->info.num_ssbos, slot + 1);

    b->cursor = nir_before_instr(instr);
    nir_def *flat = nir_imm_int(b, (int32_t)slot);
    /* A5xx has no bindless descriptor register.  The hardware SSBO block
     * indexes descriptors loaded with CP_LOAD_STATE4; keeping the flat slot
     * in component zero gives ir3_a4xx's direct-state path the index. */
    nir_def *desc = nir_vec3(b, flat, nir_imm_int(b, 0), nir_imm_int(b, 0));
    nir_def_replace(&intr->def, desc);
    return true;
}

/* The previously installed A508 ICD faulted on graphics LDGB accesses;
 * programming the native shared IBO table remains unqualified. Graphics
 * storage writes and atomics are not exposed. Read-only storage buffers use the same flat
 * pointer-backed global-load path as UBOs; the ICD supplies their pointers
 * in reserved UBO slots, independent of the ordinary sixteen UBOs. */
static bool lower_graphics_ssbo_read(nir_builder *b, nir_instr *instr, void *data)
{
    (void)data;
    if (instr->type != nir_instr_type_intrinsic)
        return false;
    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
    if (intr->intrinsic != nir_intrinsic_load_ssbo)
        return false;
    nir_scalar index = nir_scalar_resolved(intr->src[0].ssa, 0);
    if (!nir_scalar_is_const(index))
        return false;
    unsigned slot = nir_scalar_as_uint(index);
    if (slot < 17 || slot >= 25)
        return false;
    b->cursor = nir_before_instr(instr);
    nir_def *load = nir_load_ubo(b, intr->def.num_components, intr->def.bit_size,
                                nir_imm_int(b, slot), intr->src[1].ssa,
                                .align_mul = nir_intrinsic_align_mul(intr),
                                .align_offset = nir_intrinsic_align_offset(intr),
                                .range_base = 0, .range = UINT32_MAX);
    b->shader->info.num_ubos = MAX2(b->shader->info.num_ubos, slot + 1);
    nir_def_replace(&intr->def, load);
    return true;
}

/* The size of a storage buffer in a graphics stage comes from the table that
 * the ICD puts after the push constants. */
static bool lower_graphics_ssbo_size(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
    if (intr->intrinsic != nir_intrinsic_get_ssbo_size)
        return false;
    nir_scalar index = nir_scalar_resolved(intr->src[0].ssa, 0);
    uint32_t slot = 0, kind = 0;
    if (!nir_scalar_is_const(index) ||
        !find_slot(data, A5VK_PUSH_CONSTANT_SET, A5VK_PUSH_CONSTANT_BINDING,
                   &slot, &kind, NULL) || kind != A5VK_BINDING_UBO || slot > 16)
        return false;
    unsigned buffer = nir_scalar_as_uint(index) - A5VK_GRAPHICS_SSBO_BASE;
    if (buffer >= A5VK_GRAPHICS_SSBO_COUNT)
        return false;
    b->cursor = nir_before_instr(&intr->instr);
    unsigned offset = A5VK_PUSH_CONSTANT_BYTES + 4 * buffer;
    nir_def *size = nir_load_ubo(b, 1, 32, nir_imm_int(b, slot), nir_imm_int(b, offset),
                                .align_mul = 4, .range_base = offset, .range = 4);
    b->shader->info.num_ubos = MAX2(b->shader->info.num_ubos, slot + 1);
    nir_def_replace(&intr->def, size);
    return true;
}

/* On A5xx the bottom right pixel of a quad does not run if the triangle does
 * not cover it, and its registers have old data. The fine derivative of its
 * two neighbors reads that data. The same derivative of the pixel position
 * shows this: it must be exactly one step. If not, use the coarse derivative,
 * which does not read that pixel. */
static bool lower_fine_derivative(nir_builder *b, nir_intrinsic_instr *intr,
                                  void *data)
{
    (void)data;
    const bool horizontal = intr->intrinsic == nir_intrinsic_ddx_fine;
    if (!horizontal && intr->intrinsic != nir_intrinsic_ddy_fine)
        return false;

    b->cursor = nir_before_instr(&intr->instr);
    /* One number for the position. Exact, because x and y are below 4096. */
    nir_def *pixel = nir_ffloor(b, nir_load_frag_coord(b));
    nir_def *position =
        nir_fadd(b, nir_channel(b, pixel, 0),
                 nir_fmul_imm(b, nir_channel(b, pixel, 1), 4096.0));
    nir_def *step = horizontal ? nir_ddx_fine(b, position)
                               : nir_ddy_fine(b, position);
    nir_def *neighbor_ran =
        nir_feq_imm(b, step, horizontal ? 1.0 : 4096.0);

    nir_def *value = intr->src[0].ssa;
    nir_def *fine = horizontal ? nir_ddx_fine(b, value) : nir_ddy_fine(b, value);
    nir_def *coarse = horizontal ? nir_ddx_coarse(b, value)
                                 : nir_ddy_coarse(b, value);
    nir_def_replace(&intr->def,
                    nir_bcsel(b, nir_replicate(b, neighbor_ran,
                                               value->num_components),
                              fine, coarse));
    return true;
}

/* The driver draws each view of a multiview subpass on its own, and puts the
 * view into the push-constant UBO. Without multiview the index is 0. */
static bool lower_view_index(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
    if (intr->intrinsic != nir_intrinsic_load_view_index)
        return false;
    b->cursor = nir_before_instr(&intr->instr);
    uint32_t slot = 0, kind = 0;
    nir_def *view;
    if (find_slot(data, A5VK_PUSH_CONSTANT_SET, A5VK_VIEW_INDEX_BINDING, &slot, &kind, NULL)) {
        view = nir_load_ubo(b, 1, 32, nir_imm_int(b, slot), nir_imm_int(b, A5VK_VIEW_INDEX_OFFSET),
                            .align_mul = 4, .range_base = A5VK_VIEW_INDEX_OFFSET, .range = 4);
        b->shader->info.num_ubos = MAX2(b->shader->info.num_ubos, slot + 1);
    } else {
        view = nir_imm_int(b, 0);
    }
    nir_def_replace(&intr->def, view);
    return true;
}

struct robust_ctx {
    const struct lower_ctx *slots;
    uint32_t *ubo_extents;
};

/* The largest uniform buffer range that the ICD exposes. */
#define MAX_UBO_BYTES 65536

/* A uniform block has a fixed size in the shader. Keep a dynamic offset in the
 * range that its access can legally reach, and report the end of that range.
 * The ICD binds a larger copy if the descriptor is smaller, so that the shader
 * does not need the size of the descriptor. */
static bool robust_ubo_load(nir_builder *b, nir_intrinsic_instr *intr,
                            const struct robust_ctx *ctx)
{
    nir_scalar index = nir_scalar_resolved(intr->src[0].ssa, 0);
    if (!nir_scalar_is_const(index))
        return false;
    unsigned block = nir_scalar_as_uint(index);
    uint32_t push = 0;
    if (block >= A5VK_MAX_UBO_EXTENTS ||
        (find_slot(ctx->slots, A5VK_PUSH_CONSTANT_SET, A5VK_PUSH_CONSTANT_BINDING,
                   &push, NULL, NULL) && push == block))
        return false;
    uint32_t bytes = intr->def.num_components * intr->def.bit_size / 8;
    uint32_t *extent = &ctx->ubo_extents[block];
    b->cursor = nir_before_instr(&intr->instr);
    if (nir_src_is_const(intr->src[1])) {
        uint64_t end = (uint64_t)nir_src_as_uint(intr->src[1]) + bytes;
        if (end > MAX_UBO_BYTES) {
            nir_def_replace(&intr->def, nir_imm_zero(b, intr->def.num_components,
                                                     intr->def.bit_size));
            return true;
        }
        *extent = MAX2(*extent, (uint32_t)end);
        return false;
    }
    uint32_t base = nir_intrinsic_range_base(intr), range = nir_intrinsic_range(intr);
    if (range < bytes || (uint64_t)base + range > MAX_UBO_BYTES) {
        base = 0;
        range = MAX_UBO_BYTES;
        nir_intrinsic_set_range_base(intr, base);
        nir_intrinsic_set_range(intr, range);
    }
    *extent = MAX2(*extent, base + range);
    nir_def *relative = nir_iadd_imm(b, intr->src[1].ssa, -(int64_t)base);
    relative = nir_umin(b, relative, nir_imm_int(b, range - bytes));
    nir_src_rewrite(&intr->src[1], nir_iadd_imm(b, relative, base));
    return true;
}

/* An access is valid if all of its bytes are in the descriptor. The checks
 * must not add to the offset, because the sum can wrap. */
static nir_def *ssbo_access_valid(nir_builder *b, nir_def *index, nir_def *offset,
                                  unsigned bytes)
{
    nir_def *size = nir_get_ssbo_size(b, 32, index);
    return nir_iand(b, nir_uge_imm(b, size, bytes),
                    nir_uge(b, nir_iadd_imm(b, size, -(int64_t)bytes), offset));
}

static bool robust_buffer_access(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
    unsigned buffer = 0, offset = 1, bytes = 4;
    switch (intr->intrinsic) {
    case nir_intrinsic_load_ubo:
        return robust_ubo_load(b, intr, data);
    case nir_intrinsic_load_ssbo: {
        bytes = intr->def.num_components * intr->def.bit_size / 8;
        b->cursor = nir_before_instr(&intr->instr);
        nir_def *valid = ssbo_access_valid(b, intr->src[0].ssa, intr->src[1].ssa, bytes);
        /* An invalid load reads the start of the buffer, but its value is not
         * used. This is cheaper than a branch. */
        nir_src_rewrite(&intr->src[1], nir_bcsel(b, valid, intr->src[1].ssa, nir_imm_int(b, 0)));
        b->cursor = nir_after_instr(&intr->instr);
        nir_def *value = nir_bcsel(b, valid, &intr->def,
                                   nir_imm_zero(b, intr->def.num_components, intr->def.bit_size));
        nir_def_rewrite_uses_after(&intr->def, value);
        return true;
    }
    case nir_intrinsic_store_ssbo:
        buffer = 1;
        offset = 2;
        bytes = util_last_bit(nir_intrinsic_write_mask(intr)) * nir_src_bit_size(intr->src[0]) / 8;
        break;
    case nir_intrinsic_ssbo_atomic:
    case nir_intrinsic_ssbo_atomic_swap:
        break;
    default:
        return false;
    }
    bool has_dest = nir_intrinsic_infos[intr->intrinsic].has_dest;
    b->cursor = nir_before_instr(&intr->instr);
    nir_def *zero = has_dest ?
        nir_imm_zero(b, intr->def.num_components, intr->def.bit_size) : NULL;
    nir_push_if(b, ssbo_access_valid(b, intr->src[buffer].ssa, intr->src[offset].ssa, bytes));
    nir_instr *inside = nir_instr_clone(b->shader, &intr->instr);
    nir_builder_instr_insert(b, inside);
    nir_pop_if(b, NULL);
    if (has_dest)
        nir_def_rewrite_uses(&intr->def,
                             nir_if_phi(b, &nir_instr_as_intrinsic(inside)->def, zero));
    nir_instr_remove(&intr->instr);
    return true;
}

/* A5xx typed buffer images reject accesses when WIDTH wraps to zero.
 * Use ordinary SSBO accesses and Mesa's typed format conversion helpers.
 * Restrict to the plain power-of-two texel formats exposed by the ICD. */
static bool storage_texel_format(enum pipe_format format)
{
    switch (format) {
    case PIPE_FORMAT_R8_UNORM: case PIPE_FORMAT_R8_SNORM:
    case PIPE_FORMAT_R8_UINT: case PIPE_FORMAT_R8_SINT:
    case PIPE_FORMAT_R8G8_UNORM: case PIPE_FORMAT_R8G8_SNORM:
    case PIPE_FORMAT_R8G8_UINT: case PIPE_FORMAT_R8G8_SINT:
    case PIPE_FORMAT_R8G8B8A8_UNORM: case PIPE_FORMAT_R8G8B8A8_SNORM:
    case PIPE_FORMAT_R8G8B8A8_UINT: case PIPE_FORMAT_R8G8B8A8_SINT:
    case PIPE_FORMAT_R16_UNORM: case PIPE_FORMAT_R16_SNORM:
    case PIPE_FORMAT_R16_UINT: case PIPE_FORMAT_R16_SINT: case PIPE_FORMAT_R16_FLOAT:
    case PIPE_FORMAT_R16G16_UNORM: case PIPE_FORMAT_R16G16_SNORM:
    case PIPE_FORMAT_R16G16_UINT: case PIPE_FORMAT_R16G16_SINT: case PIPE_FORMAT_R16G16_FLOAT:
    case PIPE_FORMAT_R16G16B16A16_UNORM: case PIPE_FORMAT_R16G16B16A16_SNORM:
    case PIPE_FORMAT_R16G16B16A16_UINT: case PIPE_FORMAT_R16G16B16A16_SINT:
    case PIPE_FORMAT_R16G16B16A16_FLOAT:
    case PIPE_FORMAT_R32_UINT: case PIPE_FORMAT_R32_SINT: case PIPE_FORMAT_R32_FLOAT:
    case PIPE_FORMAT_R32G32_UINT: case PIPE_FORMAT_R32G32_SINT: case PIPE_FORMAT_R32G32_FLOAT:
    case PIPE_FORMAT_R32G32B32A32_UINT: case PIPE_FORMAT_R32G32B32A32_SINT:
    case PIPE_FORMAT_R32G32B32A32_FLOAT:
    case PIPE_FORMAT_R10G10B10A2_UNORM: case PIPE_FORMAT_R10G10B10A2_UINT:
    case PIPE_FORMAT_R11G11B10_FLOAT:
        return true;
    default:
        return false;
    }
}

static bool lower_storage_texel_buffer(nir_builder *b,
                                       nir_intrinsic_instr *intr,
                                       unsigned slot,
                                       enum pipe_format format)
{
    if (slot >= 8 || !storage_texel_format(format))
        return false;
    unsigned bytes = util_format_get_blocksize(format);
    unsigned shift = util_logbase2(bytes);
    unsigned bits = MIN2(bytes * 8, 32);
    unsigned words = MAX2(1, bytes / 4);
    unsigned align = MIN2(bytes, 4);
    b->cursor = nir_before_instr(&intr->instr);
    nir_def *index = nir_vec2(b, nir_imm_int(b, slot), nir_imm_int(b, 0));
    unsigned access = nir_intrinsic_access(intr);
    switch (intr->intrinsic) {
    case nir_intrinsic_image_deref_size: {
        nir_def *size = nir_get_ssbo_size(b, 32, index, .access = access);
        nir_def_replace(&intr->def, nir_ushr_imm(b, size, shift));
        break;
    }
    case nir_intrinsic_image_deref_load: {
        nir_def *offset = nir_ishl_imm(b, nir_channel(b, intr->src[1].ssa, 0), shift);
        nir_def *packed = nir_load_ssbo(b, words, bits, index, offset,
                                        .align_mul = align, .access = access);
        if (bits < 32)
            packed = nir_u2u32(b, packed);
        nir_def *value = nir_format_unpack_rgba(b, packed, format);
        nir_def_replace(&intr->def, nir_trim_vector(b, value, intr->def.num_components));
        break;
    }
    case nir_intrinsic_image_deref_store: {
        nir_def *offset = nir_ishl_imm(b, nir_channel(b, intr->src[1].ssa, 0), shift);
        nir_def *packed = nir_format_pack_rgba(b, format, intr->src[3].ssa);
        if (bits < 32)
            packed = nir_u2uN(b, packed, bits);
        nir_store_ssbo(b, packed, index, offset,
                       .write_mask = (1u << words) - 1, .align_mul = align, .access = access);
        nir_instr_remove(&intr->instr);
        break;
    }
    case nir_intrinsic_image_deref_atomic:
    case nir_intrinsic_image_deref_atomic_swap: {
        if (format != PIPE_FORMAT_R32_UINT && format != PIPE_FORMAT_R32_SINT)
            return false;
        nir_def *offset = nir_ishl_imm(b, nir_channel(b, intr->src[1].ssa, 0), 2);
        nir_def *value;
        if (intr->intrinsic == nir_intrinsic_image_deref_atomic) {
            value = nir_ssbo_atomic(b, 32, index, offset, intr->src[3].ssa,
                                    .atomic_op = nir_intrinsic_atomic_op(intr), .access = access);
        } else {
            value = nir_ssbo_atomic_swap(b, 32, index, offset, intr->src[3].ssa, intr->src[4].ssa,
                                         .atomic_op = nir_intrinsic_atomic_op(intr), .access = access);
        }
        nir_def_replace(&intr->def, value);
        break;
    }
    default:
        return false;
    }
    b->shader->info.num_ssbos = MAX2(b->shader->info.num_ssbos, slot + 1);
    return true;
}

/* A5xx storage images use ordinary indexed image intrinsics and share the
 * hardware IBO table with SSBOs. Keep image indices independent of the buffer
 * slots; IR3 adds the number of SSBOs when encoding the image instruction. */
static bool storage_image_format(enum pipe_format format)
{
    switch (format) {
    case PIPE_FORMAT_R32_UINT: case PIPE_FORMAT_R32_SINT: case PIPE_FORMAT_R32_FLOAT:
    case PIPE_FORMAT_R8G8B8A8_UNORM: case PIPE_FORMAT_R8G8B8A8_SNORM:
    case PIPE_FORMAT_R8G8B8A8_UINT: case PIPE_FORMAT_R8G8B8A8_SINT:
    case PIPE_FORMAT_R16G16B16A16_FLOAT:
    case PIPE_FORMAT_R16G16B16A16_UINT: case PIPE_FORMAT_R16G16B16A16_SINT:
    case PIPE_FORMAT_R32G32_FLOAT:
    case PIPE_FORMAT_R32G32_UINT: case PIPE_FORMAT_R32G32_SINT:
    case PIPE_FORMAT_R32G32B32A32_FLOAT:
    case PIPE_FORMAT_R32G32B32A32_UINT: case PIPE_FORMAT_R32G32B32A32_SINT:
        return true;
    default:
        return false;
    }
}

/* A508 typed RG32 and RGBA8 SNORM operations produce incorrect channel
 * data. Alias the IBO as R32_UINT words, preserving the original imageSize
 * texture descriptor and using Mesa's format conversion for the data. */
static bool lower_raw_storage_image(nir_builder *b, nir_intrinsic_instr *intr,
                                    uint32_t slot, enum pipe_format format,
                                    unsigned words)
{
    if (intr->intrinsic != nir_intrinsic_image_deref_load &&
        intr->intrinsic != nir_intrinsic_image_deref_store)
        return false;
    enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
    bool array = nir_intrinsic_image_array(intr);
    unsigned access = nir_intrinsic_access(intr) |
                      nir_src_as_deref(intr->src[0])->var->data.access;
    bool load = intr->intrinsic == nir_intrinsic_image_deref_load;
    nir_def *coord = intr->src[1].ssa;
    nir_def *sample = intr->src[2].ssa;
    nir_def *lod = intr->src[load ? 3 : 4].ssa;
    nir_def *index = nir_imm_int(b, slot);
    nir_def *packed = load ? NULL : nir_format_pack_rgba(b, format, intr->src[3].ssa);
    nir_def *values[2];
    nir_def *x = nir_imul_imm(b, nir_channel(b, coord, 0), words);
    for (unsigned i = 0; i < words; i++) {
        nir_def *p = nir_vec4(b, nir_iadd_imm(b, x, i),
                             nir_channel(b, coord, 1), nir_channel(b, coord, 2),
                             nir_channel(b, coord, 3));
        if (load) {
            values[i] = nir_image_load(b, 1, 32, index, p, sample, lod,
                                      .image_dim = dim, .image_array = array,
                                      .format = PIPE_FORMAT_R32_UINT,
                                      .dest_type = nir_type_uint32, .access = access);
        } else {
            nir_def *v = nir_channel(b, packed, i);
            nir_image_store(b, index, p, sample, nir_vec4(b, v, v, v, v), lod,
                            .image_dim = dim, .image_array = array,
                            .format = PIPE_FORMAT_R32_UINT,
                            .src_type = nir_type_uint32, .access = access);
        }
    }
    if (load) {
        nir_def *value = nir_format_unpack_rgba(b, nir_vec(b, values, words), format);
        nir_def_replace(&intr->def, nir_trim_vector(b, value, intr->def.num_components));
    } else {
        nir_instr_remove(&intr->instr);
    }
    return true;
}

static bool lower_storage_images(nir_builder *b, nir_instr *instr, void *data)
{
    const struct lower_ctx *ctx = data;
    if (instr->type != nir_instr_type_intrinsic)
        return false;
    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
    if (intr->intrinsic == nir_intrinsic_barrier &&
        (nir_intrinsic_memory_modes(intr) & nir_var_image)) {
        nir_intrinsic_set_memory_modes(intr, nir_intrinsic_memory_modes(intr) | nir_var_mem_ssbo);
        return true;
    }
    switch (intr->intrinsic) {
    case nir_intrinsic_image_deref_load:
    case nir_intrinsic_image_deref_store:
    case nir_intrinsic_image_deref_atomic:
    case nir_intrinsic_image_deref_atomic_swap:
    case nir_intrinsic_image_deref_size:
        break;
    default:
        return false;
    }

    uint32_t element = 0;
    nir_variable *var = descriptor_variable(nir_src_as_deref(intr->src[0]), &element);
    if (!var)
        return false;
    enum pipe_format format = nir_intrinsic_format(intr);
    if (format == PIPE_FORMAT_NONE)
        format = var->data.image.format;
    enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
    uint32_t slot = 0, kind = 0;
    if (!find_slot(ctx, var->data.descriptor_set, var->data.binding,
                   &slot, &kind, NULL))
        return false;
    slot += element;
    if (dim == GLSL_SAMPLER_DIM_BUF && kind == A5VK_BINDING_SSBO)
        return lower_storage_texel_buffer(b, intr, slot, format);
    if ((dim != GLSL_SAMPLER_DIM_1D && dim != GLSL_SAMPLER_DIM_2D &&
         dim != GLSL_SAMPLER_DIM_3D && dim != GLSL_SAMPLER_DIM_CUBE) ||
        !storage_image_format(format) ||
        kind != A5VK_BINDING_STORAGE_IMAGE || slot >= 4)
        return false;
    b->cursor = nir_before_instr(instr);
    /* The A5xx typed IBO operations use physical x/y/z coordinates and
     * compute the byte offset from their row and layer pitches. A 1D array
     * is physically a height-one 2D array, so insert y=0 before the layer. */
    if (dim == GLSL_SAMPLER_DIM_1D && nir_intrinsic_image_array(intr) &&
        intr->intrinsic != nir_intrinsic_image_deref_size) {
        nir_def *coord = intr->src[1].ssa;
        nir_src_rewrite(&intr->src[1],
                        nir_vec4(b, nir_channel(b, coord, 0), nir_imm_int(b, 0),
                                 nir_channel(b, coord, 1), nir_imm_int(b, 0)));
        nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);
    }
    unsigned raw_words = 0;
    if (format == PIPE_FORMAT_R8G8B8A8_SNORM)
        raw_words = 1;
    else if (format == PIPE_FORMAT_R32G32_UINT || format == PIPE_FORMAT_R32G32_SINT ||
             format == PIPE_FORMAT_R32G32_FLOAT)
        raw_words = 2;
    if (raw_words && intr->intrinsic != nir_intrinsic_image_deref_size) {
        if (!lower_raw_storage_image(b, intr, slot, format, raw_words))
            return false;
    } else {
        nir_rewrite_image_intrinsic(intr, nir_imm_int(b, slot),
                                    nir_image_intrinsic_type_default);
    }
    b->shader->info.num_images = MAX2(b->shader->info.num_images, slot + 1);
    return true;
}

static int map_stage(uint32_t stage)
{
    switch (stage) {
    case A5VK_STAGE_VERTEX: return MESA_SHADER_VERTEX;
    case A5VK_STAGE_FRAGMENT: return MESA_SHADER_FRAGMENT;
    case A5VK_STAGE_COMPUTE: return MESA_SHADER_COMPUTE;
    default: return -1;
    }
}

/* SPIR-V workgroup variables use logical derefs. IR3 consumes explicit
 * byte offsets for shared loads, stores and atomics. */
static void shared_type_info(const struct glsl_type *type, unsigned *size,
                             unsigned *alignment)
{
    unsigned component_size = glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
    *size = component_size * glsl_get_vector_elements(type);
    *alignment = component_size;
}

/* The driver reports subgroups of one invocation, which Vulkan permits. Each
 * basic operation is then a constant or a value that the shader has. */
static bool lower_basic_subgroups(nir_builder *b, nir_intrinsic_instr *intr,
                                  void *data)
{
    (void)data;
    b->cursor = nir_before_instr(&intr->instr);
    nir_def *value;
    switch (intr->intrinsic) {
    case nir_intrinsic_load_subgroup_size:
        value = nir_imm_int(b, 1);
        break;
    case nir_intrinsic_load_subgroup_invocation:
        value = nir_imm_int(b, 0);
        break;
    case nir_intrinsic_load_subgroup_id:
        value = nir_load_local_invocation_index(b);
        break;
    case nir_intrinsic_load_num_subgroups: {
        nir_def *size = nir_load_workgroup_size(b);
        value = nir_imul(b, nir_imul(b, nir_channel(b, size, 0),
                                     nir_channel(b, size, 1)),
                         nir_channel(b, size, 2));
        break;
    }
    case nir_intrinsic_elect:
        value = nir_imm_true(b);
        break;
    case nir_intrinsic_barrier:
        /* One invocation does not wait for itself and sees its own writes. */
        if (nir_intrinsic_execution_scope(intr) > SCOPE_SUBGROUP ||
            nir_intrinsic_memory_scope(intr) > SCOPE_SUBGROUP)
            return false;
        nir_instr_remove(&intr->instr);
        return true;
    default:
        return false;
    }
    nir_def_replace(&intr->def, value);
    return true;
}

/* An input attachment is a texture that a fragment reads at its own position.
 * The driver draws to one layer, so the fetch has a layer coordinate only in a
 * multiview subpass, where each view reads its own layer. */
static bool lower_input_attachment(nir_builder *b, nir_intrinsic_instr *intr,
                                   void *data)
{
    uint32_t slot = 0, kind = 0;
    bool layered = find_slot(data, A5VK_PUSH_CONSTANT_SET, A5VK_VIEW_INDEX_BINDING, &slot, &kind, NULL);
    if (intr->intrinsic != nir_intrinsic_image_deref_load)
        return false;
    enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
    bool multisampled = dim == GLSL_SAMPLER_DIM_SUBPASS_MS;
    if (dim != GLSL_SAMPLER_DIM_SUBPASS && !multisampled)
        return false;
    b->cursor = nir_before_instr(&intr->instr);
    nir_def *position = nir_f2i32(b, nir_build_frag_coord(b, 2));
    nir_def *coord = nir_iadd(b, position, nir_trim_vector(b, intr->src[1].ssa, 2));
    if (layered)
        coord = nir_vec3(b, nir_channel(b, coord, 0), nir_channel(b, coord, 1), nir_load_view_index(b));
    nir_tex_instr *tex = nir_tex_instr_create(b->shader, 3);
    tex->op = multisampled ? nir_texop_txf_ms : nir_texop_txf;
    tex->sampler_dim = multisampled ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D;
    tex->dest_type = nir_intrinsic_dest_type(intr);
    tex->is_array = layered;
    tex->coord_components = layered ? 3 : 2;
    tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, intr->src[0].ssa);
    tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
    tex->src[2] = multisampled ?
        nir_tex_src_for_ssa(nir_tex_src_ms_index, intr->src[2].ssa) :
        nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
    nir_def_init(&tex->instr, &tex->def, nir_tex_instr_dest_size(tex), 32);
    nir_builder_instr_insert(b, &tex->instr);
    nir_def_replace(&intr->def, nir_trim_vector(b, &tex->def, intr->def.num_components));
    return true;
}

/* Graphics stages only read storage images and storage texel buffers, because
 * the driver does not report stores from them. A read is a texel fetch. Other
 * operations stay in the shader and make the compilation fail. */
static bool lower_graphics_image_read(nir_builder *b, nir_intrinsic_instr *intr,
                                      void *data)
{
    (void)data;
    bool size = intr->intrinsic == nir_intrinsic_image_deref_size;
    if (!size && intr->intrinsic != nir_intrinsic_image_deref_load)
        return false;
    enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
    unsigned components;
    switch (dim) {
    case GLSL_SAMPLER_DIM_1D: case GLSL_SAMPLER_DIM_BUF: components = 1; break;
    case GLSL_SAMPLER_DIM_2D: components = 2; break;
    case GLSL_SAMPLER_DIM_3D: components = 3; break;
    default: return false;
    }
    bool array = nir_intrinsic_image_array(intr);
    components += array;
    b->cursor = nir_before_instr(&intr->instr);
    bool lod = dim != GLSL_SAMPLER_DIM_BUF;
    nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1 + !size + lod);
    tex->op = size ? nir_texop_txs : nir_texop_txf;
    tex->sampler_dim = dim;
    tex->is_array = array;
    tex->dest_type = size ? nir_type_int32 : nir_intrinsic_dest_type(intr);
    unsigned src = 0;
    tex->src[src++] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, intr->src[0].ssa);
    if (!size) {
        tex->coord_components = components;
        tex->src[src++] = nir_tex_src_for_ssa(nir_tex_src_coord,
            nir_trim_vector(b, intr->src[1].ssa, components));
    }
    if (lod)
        tex->src[src++] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
    nir_def_init(&tex->instr, &tex->def, nir_tex_instr_dest_size(tex), 32);
    nir_builder_instr_insert(b, &tex->instr);
    nir_def_replace(&intr->def, nir_trim_vector(b, &tex->def, intr->def.num_components));
    return true;
}

/* SPIR-V has no level in a size query of a multisampled image, but ir3 needs
 * one. */
static bool add_size_query_level(nir_builder *b, nir_instr *instr, void *data)
{
    (void)data;
    if (instr->type != nir_instr_type_tex)
        return false;
    nir_tex_instr *tex = nir_instr_as_tex(instr);
    if (tex->op != nir_texop_txs || nir_tex_instr_src_index(tex, nir_tex_src_lod) >= 0)
        return false;
    b->cursor = nir_before_instr(instr);
    nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_int(b, 0));
    return true;
}

/* Sets the bit of each storage buffer slot that the shader uses. */
static bool gather_ssbo_slot(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
    (void)b;
    uint32_t *used = data;
    unsigned buffer = 0;
    switch (intr->intrinsic) {
    case nir_intrinsic_store_ssbo:
        buffer = 1;
        break;
    case nir_intrinsic_load_ssbo:
    case nir_intrinsic_ssbo_atomic:
    case nir_intrinsic_ssbo_atomic_swap:
    case nir_intrinsic_get_ssbo_size:
        break;
    default:
        return false;
    }
    nir_scalar slot = nir_scalar_resolved(intr->src[buffer].ssa, 0);
    if (nir_scalar_is_const(slot) && nir_scalar_as_uint(slot) < 32)
        *used |= 1u << nir_scalar_as_uint(slot);
    else
        *used = UINT32_MAX;
    return false;
}

/* These logical operations must be lowered before entering ir3. Returning
 * an error here avoids its fatal unsupported-intrinsic path for shaders
 * whose resource layout the current bridge cannot resolve. */
static bool has_unlowered_resources(nir_shader *nir)
{
    nir_foreach_function_impl(impl, nir) {
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type == nir_instr_type_tex) {
                    const nir_tex_instr *tex = nir_instr_as_tex(instr);
                    if (nir_tex_instr_src_index(tex, nir_tex_src_texture_deref) >= 0 ||
                        nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref) >= 0)
                        return true;
                }
                if (instr->type != nir_instr_type_intrinsic)
                    continue;
                const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (nir->info.stage != MESA_SHADER_COMPUTE &&
                    strstr(nir_intrinsic_infos[intr->intrinsic].name, "ssbo"))
                    return true;
                if (!strncmp(nir_intrinsic_infos[intr->intrinsic].name, "image_deref_", 12) ||
                    !strncmp(nir_intrinsic_infos[intr->intrinsic].name, "bindless_image_", 15))
                    return true;
                switch (intr->intrinsic) {
                case nir_intrinsic_load_push_constant:
                case nir_intrinsic_load_vulkan_descriptor:
                case nir_intrinsic_vulkan_resource_index:
                case nir_intrinsic_vulkan_resource_reindex:
                case nir_intrinsic_deref_atomic:
                case nir_intrinsic_deref_atomic_swap:
                    return true;
                default:
                    break;
                }
            }
        }
    }
    return false;
}

const char *a5vk_compiler_version(void)
{
    return "a5vk-compiler/1 mesa-26.3.1 ir3-a5xx";
}

/* Export a versioned ELF symbol so packaging can check the ABI without
 * executing target code. Derive its name from the actual header constant. */
#define A5VK_ABI_SYMBOL_INNER(version) a5vk_compiler_abi_v##version
#define A5VK_ABI_SYMBOL(version) A5VK_ABI_SYMBOL_INNER(version)
__attribute__((visibility("default")))
const unsigned A5VK_ABI_SYMBOL(A5VK_COMPILER_ABI_VERSION) =
    A5VK_COMPILER_ABI_VERSION;

void a5vk_free_compiled_shader(struct a5vk_compiled_shader *shader)
{
    if (!shader)
        return;
    free(shader->code);
    free(shader->const_values);
    memset(shader, 0, sizeof(*shader));
}

int a5vk_compile_spirv(const struct a5vk_compile_request *request,
                       struct a5vk_compiled_shader *out)
{
    if (!request || !out || request->abi_version != A5VK_COMPILER_ABI_VERSION)
        return -1;
    memset(out, 0, sizeof(*out));
    out->abi_version = A5VK_COMPILER_ABI_VERSION;
    if (!request->spirv || request->spirv_size == 0 ||
        request->spirv_size % 4 != 0)
        return -2;
    int stage = map_stage(request->stage);
    if (stage < 0)
        return -3;

    pthread_once(&compiler_once, init_compiler);
    if (compiler_status != 0 || !compiler)
        return -4;

    struct spirv_to_nir_options spirv_options = {
        .environment = NIR_SPIRV_VULKAN,
        .mediump_16bit_alu = true,
        .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
        .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,
        .phys_ssbo_addr_format = nir_address_format_64bit_global,
        .push_const_addr_format = nir_address_format_logical,
        .shared_addr_format = nir_address_format_32bit_offset,
        .global_addr_format = nir_address_format_64bit_global,
        .min_ubo_alignment = 64,
        .min_ssbo_alignment = 4,
    };
    const char *entry_point =
        (request->entry_point && request->entry_point[0]) ? request->entry_point
                                                          : "main";
    const nir_shader_compiler_options *nir_opts =
        ir3_get_compiler_options(compiler);
    struct nir_spirv_specialization *spec = NULL;
    if (request->spec_constant_count) {
        if (!request->spec_constants || request->spec_constant_count % 4)
            return -12;
        unsigned count = request->spec_constant_count / 4;
        spec = vtn_alloc_specialization(count);
        if (!spec)
            return -12;
        for (unsigned i = 0; i < count; i++) {
            const uint32_t *entry = &request->spec_constants[i * 4];
            unsigned size = entry[1];
            uint64_t value = (uint64_t)entry[2] | ((uint64_t)entry[3] << 32);
            if ((size != 1 && size != 2 && size != 4 && size != 8) ||
                (size <= 4 && entry[3] != 0) ||
                !vtn_add_specialization_entry(spec, i, entry[0], size,
                                              &value, false)) {
                vtn_free_specialization(spec);
                return -12;
            }
        }
    }
    nir_shader *nir = spirv_to_nir(
        (const uint32_t *)request->spirv, request->spirv_size / 4, spec,
        stage, entry_point, &spirv_options, nir_opts);
    vtn_free_specialization(spec);
    if (!nir)
        return -5;

    bool progress;
    NIR_PASS(progress, nir, nir_lower_variable_initializers, nir_var_function_temp);
    NIR_PASS(progress, nir, nir_lower_returns);
    NIR_PASS(progress, nir, nir_inline_functions);
    /* Inlined helper implementations must be removed before localizing
     * private globals, otherwise their derefs still count as separate uses.
     * Initialize globals once at entry to the shader, after inlining. */
    nir_remove_non_entrypoints(nir);
    /* Outputs can also have an initial value. */
    NIR_PASS(progress, nir, nir_lower_variable_initializers,
             nir_var_shader_temp | nir_var_shader_out);
    NIR_PASS(progress, nir, nir_opt_copy_prop);
    NIR_PASS(progress, nir, nir_opt_constant_folding);
    NIR_PASS(progress, nir, nir_opt_deref);
    /* Two shaders with the same expression for an invariant output must get
     * the same value. The members of gl_PerVertex have their own qualifiers,
     * so they must be separate variables first. */
    NIR_PASS(progress, nir, nir_split_var_copies);
    NIR_PASS(progress, nir, nir_split_per_member_structs);
    NIR_PASS(progress, nir, nir_propagate_invariant, false);
    /* The hardware puts the point coordinate into a varying. */
    if (stage == MESA_SHADER_FRAGMENT) {
        const nir_lower_sysvals_to_varyings_options varyings = { .point_coord = true };
        NIR_PASS(progress, nir, nir_lower_sysvals_to_varyings, &varyings);
    }

    struct compile_slot stack_slots[64];
    uint32_t slot_count = request->binding_count;
    if (slot_count > ARRAY_SIZE(stack_slots) || (slot_count && !request->bindings)) {
        ralloc_free(nir);
        return -6;
    }
    for (uint32_t i = 0; i < slot_count; i++) {
        stack_slots[i].set = request->bindings[i].set;
        stack_slots[i].binding = request->bindings[i].binding;
        stack_slots[i].slot = request->bindings[i].flat_slot;
        stack_slots[i].kind = request->bindings[i].kind;
        stack_slots[i].sampler_slot = request->bindings[i].sampler_slot;
    }
    struct lower_ctx lower_ctx = { stack_slots, slot_count };

    /* With early fragment tests, the depth from the shader has no effect. */
    if (stage == MESA_SHADER_FRAGMENT && nir->info.fs.early_fragment_tests) {
        nir_foreach_variable_with_modes_safe(var, nir, nir_var_shader_out) {
            if (var->data.location == FRAG_RESULT_DEPTH)
                var->data.mode = nir_var_shader_temp;
        }
        NIR_PASS(progress, nir, nir_fixup_deref_modes);
    }

    /* This must come before the texture derefs get their table slots. */
    if (stage == MESA_SHADER_FRAGMENT)
        nir_shader_intrinsics_pass(nir, lower_input_attachment,
                                   nir_metadata_control_flow, &lower_ctx);
    if (stage != MESA_SHADER_COMPUTE)
        nir_shader_intrinsics_pass(nir, lower_graphics_image_read,
                                   nir_metadata_control_flow, NULL);

    if (stage == MESA_SHADER_FRAGMENT)
        nir_shader_intrinsics_pass(nir, lower_fine_derivative,
                                   nir_metadata_control_flow, NULL);

    /* SPIR-V translation alone does not populate fragment helper-lane
     * requirements. Gather them while resource and varying variables still
     * have their original locations, before flattening descriptor slots.
     * For compute, this tells the register allocator about barriers: all
     * threads of a workgroup must fit in the register file, or they wait for
     * each other forever and the GPU hangs. */
    if (stage != MESA_SHADER_VERTEX)
        nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

    struct tex_lower_ctx tex_ctx = { .bindings = &lower_ctx };
    nir_shader_instructions_pass(nir, lower_tex_derefs,
                                 nir_metadata_control_flow, &tex_ctx);
    /* The hardware uses one gradient for a group of four vertices. Calculate
     * the level of detail for each vertex in the shader. */
    if (stage == MESA_SHADER_VERTEX) {
        const nir_lower_tex_options gradients = { .lower_txd = true };
        NIR_PASS(progress, nir, nir_lower_tex, &gradients);
    }

    NIR_PASS(progress, nir, nir_lower_global_vars_to_local);
    NIR_PASS(progress, nir, nir_lower_explicit_io, nir_var_mem_push_const,
             nir_address_format_32bit_offset);
    nir_shader_instructions_pass(nir, lower_push_constant,
                                 nir_metadata_control_flow, &lower_ctx);
    NIR_PASS(progress, nir, nir_lower_explicit_io,
             nir_var_mem_ubo | nir_var_mem_ssbo,
             nir_address_format_vec2_index_32bit_offset);
    if (stage != MESA_SHADER_COMPUTE) {
        ir3_nir_lower_io_vars_to_temporaries(nir);
        nir_assign_io_var_locations(nir, nir_var_shader_in);
        nir_assign_io_var_locations(nir, nir_var_shader_out);
        ir3_nir_lower_io(nir);
    }
    NIR_PASS(progress, nir, nir_lower_system_values);
    if (stage == MESA_SHADER_COMPUTE) {
        NIR_PASS(progress, nir, nir_lower_vars_to_explicit_types,
                 nir_var_mem_shared, shared_type_info);
        NIR_PASS(progress, nir, nir_lower_explicit_io, nir_var_mem_shared,
                 nir_address_format_32bit_offset);
        nir_shader_intrinsics_pass(nir, lower_basic_subgroups,
                                   nir_metadata_control_flow, NULL);
        const nir_lower_compute_system_values_options compute_opts = {
            .has_base_workgroup_id = true,
        };
        NIR_PASS(progress, nir, nir_lower_compute_system_values, &compute_opts);
    }

    NIR_PASS(progress, nir, nir_opt_constant_folding);
    nir_shader_instructions_pass(nir, lower_vulkan_resource,
                                 nir_metadata_control_flow, &lower_ctx);
    if (stage == MESA_SHADER_COMPUTE)
        nir_shader_instructions_pass(nir, lower_storage_images,
                                     nir_metadata_control_flow, &lower_ctx);
    if (request->robust_buffer_access) {
        struct robust_ctx robust = { &lower_ctx, out->ubo_extents };
        NIR_PASS(progress, nir, nir_opt_constant_folding);
        nir_shader_intrinsics_pass(nir, robust_buffer_access,
                                   nir_metadata_none, &robust);
    }
    if (stage != MESA_SHADER_COMPUTE) {
        NIR_PASS(progress, nir, nir_opt_constant_folding);
        nir_shader_intrinsics_pass(nir, lower_view_index,
                                   nir_metadata_control_flow, &lower_ctx);
        nir_shader_intrinsics_pass(nir, lower_graphics_ssbo_size,
                                   nir_metadata_control_flow, &lower_ctx);
        nir_shader_instructions_pass(nir, lower_graphics_ssbo_read,
                                     nir_metadata_control_flow, NULL);
        nir->info.num_ssbos = 0;
    }
    nir_shader_instructions_pass(nir, add_size_query_level,
                                 nir_metadata_control_flow, NULL);
    NIR_PASS(progress, nir, nir_opt_dce);
    if (has_unlowered_resources(nir)) {
        if (getenv("A5VK_DEBUG"))
            nir_print_shader(nir, stderr);
        ralloc_free(nir);
        return -11;
    }

    /* Keep storage-image texture slots after the ordinary texture table. */
    nir->info.num_textures = MAX2(nir->info.num_textures, tex_ctx.num_textures);
    struct ir3_shader_options shader_opts = {
        .api_wavesize = IR3_SINGLE_OR_DOUBLE,
        .real_wavesize = IR3_SINGLE_OR_DOUBLE,
    };
    if (request->robust_buffer_access)
        shader_opts.nir_options.robust_modes = nir_var_mem_ubo | nir_var_mem_ssbo;
    /* Lowers the operations that A5xx does not have, for example projective
     * texture lookups and frexp. ir3 ends the process if it finds them. */
    ir3_finalize_nir(compiler, &shader_opts.nir_options, nir);
    if (stage == MESA_SHADER_COMPUTE)
        nir_shader_intrinsics_pass(nir, gather_ssbo_slot, nir_metadata_all,
                                   &out->ssbo_slots_used);
    unsigned shared_size = nir->info.shared_size;
    struct ir3_shader *shader = ir3_shader_from_nir(compiler, nir, &shader_opts);
    if (!shader) {
        ralloc_free(nir);
        return -7;
    }
    if (stage == MESA_SHADER_COMPUTE)
        shader->cs.req_local_mem = shared_size;
    /* Without this key, ir3 interpolates centroid inputs at the pixel center,
     * which can be outside the triangle. */
    struct ir3_shader_key key = {.msaa = stage == MESA_SHADER_FRAGMENT};
    struct ir3_shader_variant *v = ir3_shader_create_variant(shader, &key, false);
    if (!v) {
        ir3_shader_destroy(shader);
        return -8;
    }

    out->workgroup_size[0] = v->local_size[0];
    out->workgroup_size[1] = v->local_size[1];
    out->workgroup_size[2] = v->local_size[2];
    out->workgroup_size_variable = v->local_size_variable;
    out->constlen = v->constlen;
    out->instrlen = v->instrlen;
    out->max_reg = v->info.max_reg;
    out->max_half_reg = v->info.max_half_reg;
    out->double_threadsize = v->info.double_threadsize;
    out->branchstack = ir3_shader_branchstack_hw(v);
    out->local_invocation_regid =
        ir3_find_sysval_regid(v, SYSTEM_VALUE_LOCAL_INVOCATION_ID);
    out->workgroup_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_WORKGROUP_ID);
    out->num_ssbos = v->num_ssbos;
    out->num_samplers = tex_ctx.num_samplers;
    out->num_textures = tex_ctx.num_textures;
    out->texture_slots_used = tex_ctx.textures_used;
    out->sampler_slots_used = tex_ctx.samplers_used;
    out->has_ssbo = v->has_ssbo;
    out->bindless_ibo = v->bindless_ibo;
    out->pvtmem_size = v->pvtmem_size;
    out->shared_size = v->shared_size;
    out->info_size = v->info.size;
    out->info_constant_data_offset = v->info.constant_data_offset;
    out->info_sizedwords = v->info.sizedwords;
    const struct ir3_const_state *const_state = ir3_const_state(v);
    out->num_driver_params = const_state->num_driver_params;
    out->driver_params_offset_vec4 =
        const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
    out->driver_params_size_vec4 =
        const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].size_vec4;
    out->subgroup_size = v->info.subgroup_size;
    out->num_ubos = const_state->num_ubos;
    out->ubo_ptrs_offset_vec4 =
        const_state->allocs.consts[IR3_CONST_ALLOC_UBO_PTRS].offset_vec4;
    out->ubo_ptrs_size_vec4 =
        const_state->allocs.consts[IR3_CONST_ALLOC_UBO_PTRS].size_vec4;
    out->consts_ubo_idx = const_state->consts_ubo.idx;
    out->num_ubo_ranges = const_state->ubo_state.num_enabled;
    if (out->num_ubo_ranges > A5VK_MAX_UBO_RANGES)
        out->num_ubo_ranges = A5VK_MAX_UBO_RANGES;
    for (uint32_t i = 0; i < out->num_ubo_ranges; i++) {
        const struct ir3_ubo_range *r = &const_state->ubo_state.range[i];
        out->ubo_ranges[i].block = r->ubo.block;
        out->ubo_ranges[i].offset_bytes = r->offset;
        out->ubo_ranges[i].start_bytes = r->start;
        out->ubo_ranges[i].size_bytes = r->end - r->start;
    }
    out->pos_regid = ir3_find_output_regid(v, VARYING_SLOT_POS);
    out->psize_regid = ir3_find_output_regid(v, VARYING_SLOT_PSIZ);
    out->color0_regid = ir3_find_output_regid(v, FRAG_RESULT_COLOR);
    if (out->color0_regid == INVALID_REG)
        out->color0_regid = ir3_find_output_regid(v, FRAG_RESULT_DATA0);
    if (out->color0_regid == INVALID_REG)
        out->color0_regid = ir3_find_output_regid(v, VARYING_SLOT_COL0);
    out->vertex_id_regid =
        ir3_find_sysval_regid(v, SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
    out->color0_mrt = v->color0_mrt;
    out->writes_pos = v->writes_pos;
    out->writes_psize = v->writes_psize;
    out->frag_face = v->frag_face;
    out->fragcoord_compmask = v->fragcoord_compmask;
    out->need_pixlod = v->need_pixlod;
    out->no_earlyz = v->no_earlyz;
    out->has_kill = v->has_kill;
    out->total_in = v->total_in;
    out->inputs_count = MIN2(v->inputs_count, A5VK_MAX_SHADER_INPUTS);
    for (uint32_t i = 0; i < out->inputs_count; i++) {
        out->inputs[i].slot = v->inputs[i].slot;
        out->inputs[i].regid = v->inputs[i].regid;
        out->inputs[i].compmask = v->inputs[i].compmask;
        out->inputs[i].inloc = v->inputs[i].inloc;
        out->inputs[i].flags =
            (v->inputs[i].sysval ? 1u : 0u) |
            (v->inputs[i].bary ? 2u : 0u) |
            (v->inputs[i].rasterflat ? 4u : 0u) |
            (v->inputs[i].half ? 8u : 0u) |
            (v->inputs[i].flat ? 16u : 0u);
    }
    out->outputs_count = MIN2(v->outputs_count, A5VK_MAX_SHADER_OUTPUTS);
    for (uint32_t i = 0; i < out->outputs_count; i++) {
        out->outputs[i].slot = v->outputs[i].slot;
        out->outputs[i].regid = v->outputs[i].regid;
        out->outputs[i].flags = v->outputs[i].half ? 1u : 0u;
    }

    out->images.dims_offset_vec4 =
        const_state->allocs.consts[IR3_CONST_ALLOC_IMAGE_DIMS].offset_vec4;
    out->images.dims_size_vec4 =
        const_state->allocs.consts[IR3_CONST_ALLOC_IMAGE_DIMS].size_vec4;
    out->images.dims_mask = const_state->image_dims.mask;
    for (uint32_t i = 0; i < A5VK_MAX_STORAGE_IMAGES; i++) {
        out->images.dims_offsets[i] = const_state->image_dims.off[i];
        if (v->image_mapping.image_to_tex[i] != UAV_INVALID) {
            out->images.texture_mask |= 1u << i;
            out->images.texture_slots[i] = v->image_mapping.image_to_tex[i] + v->image_mapping.tex_base;
        }
    }

    if (v->info.size && v->bin) {
        /* Mesa's assembled shader BO includes aligned instruction padding
         * and appended constant data. sizedwords covers only instructions;
         * constant_data_offset is an offset into the full info.size blob. */
        size_t code_dwords = ((size_t)v->info.size + sizeof(uint32_t) - 1) /
                             sizeof(uint32_t);
        out->code = calloc(code_dwords, sizeof(uint32_t));
        if (!out->code) {
            ralloc_free(v);
            ir3_shader_destroy(shader);
            return -9;
        }
        memcpy(out->code, v->bin, v->info.size);
        out->code_dwords = (uint32_t)code_dwords;
    }

    out->const_base_vec4 = const_state ? const_state->allocs.max_const_offset_vec4 : 0;
    out->const_count = v->imm_state.count;
    if (v->imm_state.count && v->imm_state.values) {
        out->const_values = malloc((size_t)v->imm_state.count * sizeof(uint32_t));
        if (!out->const_values) {
            a5vk_free_compiled_shader(out);
            ralloc_free(v);
            ir3_shader_destroy(shader);
            return -10;
        }
        memcpy(out->const_values, v->imm_state.values,
               (size_t)v->imm_state.count * sizeof(uint32_t));
    }

    ralloc_free(v);
    ir3_shader_destroy(shader);
    return 0;
}

/* Vulkan BC formats are contiguous from 131 to 146. Reuse the Mesa
 * software texel fetchers for CPU blits from block-compressed images. */
int a5vk_decode_bc_texel(uint32_t format, const uint8_t *block,
                         size_t size, uint32_t x, uint32_t y, float *rgba)
{
    static const enum pipe_format formats[] = {
        PIPE_FORMAT_DXT1_RGB, PIPE_FORMAT_DXT1_SRGB,
        PIPE_FORMAT_DXT1_RGBA, PIPE_FORMAT_DXT1_SRGBA,
        PIPE_FORMAT_DXT3_RGBA, PIPE_FORMAT_DXT3_SRGBA,
        PIPE_FORMAT_DXT5_RGBA, PIPE_FORMAT_DXT5_SRGBA,
        PIPE_FORMAT_RGTC1_UNORM, PIPE_FORMAT_RGTC1_SNORM,
        PIPE_FORMAT_RGTC2_UNORM, PIPE_FORMAT_RGTC2_SNORM,
        PIPE_FORMAT_BPTC_RGB_UFLOAT, PIPE_FORMAT_BPTC_RGB_FLOAT,
        PIPE_FORMAT_BPTC_RGBA_UNORM, PIPE_FORMAT_BPTC_SRGBA,
    };
    if (format < 131 || format > 146 || !block || !rgba || x >= 4 || y >= 4)
        return -1;
    enum pipe_format pfmt = formats[format - 131];
    if (size != util_format_get_blocksize(pfmt))
        return -1;
    util_format_fetch_rgba_func_ptr fetch = util_format_fetch_rgba_func(pfmt);
    if (!fetch)
        return -1;
    fetch(rgba, block, x, y);
    return 0;
}
