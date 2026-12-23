//! Bounded binary framing and ABI-v7 metadata validation for the isolated a5vk
//! compiler worker (#71).

use std::io::{self, Read, Write};

pub const MAGIC: [u8; 4] = *b"A5WK";
pub const PROTOCOL_VERSION: u32 = 6;
pub const EXPECTED_ABI_VERSION: u32 = 9;

pub const STAGE_VERTEX: u32 = 0;
pub const STAGE_FRAGMENT: u32 = 1;
pub const STAGE_COMPUTE: u32 = 2;

pub const MAX_SPIRV_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_BINDINGS: usize = 256;
/// Maximum `spec_constants` u32 words (4 words `[id, byte_size, low, high]` per entry).
pub const MAX_SPEC_CONSTANTS: usize = 1024;
pub const MAX_ENTRY_NAME_BYTES: usize = 256;
pub const MAX_CODE_DWORDS: usize = 256 * 1024;
pub const MAX_CONST_VALUES: usize = 16 * 1024;
pub const MAX_UBO_RANGES: usize = 16;
pub const MAX_UBO_EXTENTS: usize = 17;
pub const MAX_SHADER_INPUTS: usize = 32;
pub const MAX_SHADER_OUTPUTS: usize = 32;
pub const MAX_STORAGE_IMAGES: usize = 4;
pub const MAX_ERROR_BYTES: usize = 1024;
pub const MAX_REQUEST_BYTES: usize = MAX_SPIRV_BYTES + 64 * 1024;
pub const MAX_RESPONSE_BYTES: usize = (MAX_CODE_DWORDS + MAX_CONST_VALUES) * 4 + 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindingMap {
    pub set: u32,
    pub binding: u32,
    pub flat_slot: u32,
    pub kind: u32,
    pub sampler_slot: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileRequest {
    pub abi_version: u32,
    pub stage: u32,
    pub entry_point: String,
    pub spirv: Vec<u8>,
    pub bindings: Vec<BindingMap>,
    pub spec_constants: Vec<u32>,
    pub robust_buffer_access: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UboRange {
    pub block: u32,
    pub offset_bytes: u32,
    pub start_bytes: u32,
    pub size_bytes: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderInput {
    pub slot: u32,
    pub regid: u32,
    pub compmask: u32,
    pub inloc: u32,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderOutput {
    pub slot: u32,
    pub regid: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StorageImageState {
    pub dims_offset_vec4: u32,
    pub dims_size_vec4: u32,
    pub dims_mask: u32,
    pub dims_offsets: [u32; MAX_STORAGE_IMAGES],
    pub texture_mask: u32,
    pub texture_slots: [u32; MAX_STORAGE_IMAGES],
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompiledShaderBlob {
    pub abi_version: u32,
    pub stage: u32,
    pub code: Vec<u32>,
    pub workgroup_size: [u32; 3],
    pub workgroup_size_variable: bool,
    pub const_base_vec4: u32,
    pub const_values: Vec<u32>,
    pub constlen: u32,
    pub instrlen: u32,
    pub max_reg: u32,
    pub max_half_reg: u32,
    pub double_threadsize: bool,
    pub branchstack: u32,
    pub local_invocation_regid: u32,
    pub workgroup_regid: u32,
    pub num_ssbos: u32,
    pub num_samplers: u32,
    pub num_textures: u32,
    pub has_ssbo: bool,
    pub bindless_ibo: bool,
    pub pvtmem_size: u32,
    pub shared_size: u32,
    pub info_size: u32,
    pub info_constant_data_offset: u32,
    pub info_sizedwords: u32,
    pub num_driver_params: u32,
    pub driver_params_offset_vec4: u32,
    pub driver_params_size_vec4: u32,
    pub subgroup_size: u32,
    pub num_ubos: u32,
    pub ubo_ptrs_offset_vec4: u32,
    pub ubo_ptrs_size_vec4: u32,
    pub consts_ubo_idx: i32,
    pub ubo_ranges: Vec<UboRange>,
    pub pos_regid: u32,
    pub psize_regid: u32,
    pub color0_regid: u32,
    pub vertex_id_regid: u32,
    pub color0_mrt: u32,
    pub writes_pos: bool,
    pub writes_psize: bool,
    pub frag_face: bool,
    pub fragcoord_compmask: u32,
    pub need_pixlod: bool,
    pub no_earlyz: bool,
    pub has_kill: bool,
    pub total_in: u32,
    pub inputs: Vec<ShaderInput>,
    pub outputs: Vec<ShaderOutput>,
    pub images: StorageImageState,
    /// The end of the bytes that a robust shader reads from each UBO.
    pub ubo_extents: [u32; MAX_UBO_EXTENTS],
    /// One bit for each texture slot that the shader uses. A slot without its
    /// bit can have no descriptor.
    pub texture_slots_used: u32,
    pub sampler_slots_used: u32,
    pub ssbo_slots_used: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileResponse {
    Ok(Box<CompiledShaderBlob>),
    Err { code: i32, message: String },
}

#[derive(Debug, PartialEq, Eq)]
pub enum ProtocolError {
    TooLarge(&'static str),
    InvalidFormat(&'static str),
    InvalidMetadata(&'static str),
    Io(String),
}

impl From<io::Error> for ProtocolError {
    fn from(err: io::Error) -> Self {
        ProtocolError::Io(err.to_string())
    }
}

impl CompileRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.abi_version != EXPECTED_ABI_VERSION {
            return Err(ProtocolError::InvalidMetadata("unexpected ABI version"));
        }
        if self.stage > STAGE_COMPUTE {
            return Err(ProtocolError::InvalidMetadata("unknown shader stage"));
        }
        if self.entry_point.is_empty() || self.entry_point.len() > MAX_ENTRY_NAME_BYTES {
            return Err(ProtocolError::TooLarge("invalid entry_point length"));
        }
        if self.entry_point.as_bytes().contains(&0) {
            return Err(ProtocolError::InvalidMetadata("interior NUL in entry_point"));
        }
        if self.spirv.is_empty()
            || !self.spirv.len().is_multiple_of(4)
            || self.spirv.len() > MAX_SPIRV_BYTES
        {
            return Err(ProtocolError::TooLarge("invalid SPIR-V byte length"));
        }
        if self.bindings.len() > MAX_BINDINGS {
            return Err(ProtocolError::TooLarge("too many bindings"));
        }
        if self.spec_constants.len() > MAX_SPEC_CONSTANTS
            || !self.spec_constants.len().is_multiple_of(4)
        {
            return Err(ProtocolError::InvalidMetadata(
                "spec_constants must be 4-word [id, byte_size, low, high] tuples within limit",
            ));
        }
        for entry in self.spec_constants.as_chunks::<4>().0 {
            let byte_size = entry[1];
            let high_word = entry[3];
            if !matches!(byte_size, 1 | 2 | 4 | 8) {
                return Err(ProtocolError::InvalidMetadata(
                    "invalid spec_constant byte_size (expected 1, 2, 4, or 8)",
                ));
            }
            if byte_size <= 4 && high_word != 0 {
                return Err(ProtocolError::InvalidMetadata(
                    "non-zero high_word for <=4-byte spec_constant",
                ));
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        self.validate()?;
        let mut out = Vec::with_capacity(
            64 + self.entry_point.len()
                + self.spirv.len()
                + self.bindings.len() * 20
                + self.spec_constants.len() * 4,
        );
        push_u32(&mut out, self.abi_version);
        push_u32(&mut out, self.stage);
        push_bool(&mut out, self.robust_buffer_access);
        push_u32(&mut out, self.entry_point.len() as u32);
        out.extend_from_slice(self.entry_point.as_bytes());
        push_u32(&mut out, self.bindings.len() as u32);
        for b in &self.bindings {
            push_u32(&mut out, b.set);
            push_u32(&mut out, b.binding);
            push_u32(&mut out, b.flat_slot);
            push_u32(&mut out, b.kind);
            push_u32(&mut out, b.sampler_slot);
        }
        push_u32(&mut out, self.spec_constants.len() as u32);
        for &c in &self.spec_constants {
            push_u32(&mut out, c);
        }
        push_u32(&mut out, self.spirv.len() as u32);
        out.extend_from_slice(&self.spirv);
        if out.len() > MAX_REQUEST_BYTES {
            return Err(ProtocolError::TooLarge("encoded request exceeds limit"));
        }
        Ok(out)
    }

    pub fn decode(mut bytes: &[u8]) -> Result<Self, ProtocolError> {
        let abi_version = read_u32(&mut bytes)?;
        let stage = read_u32(&mut bytes)?;
        let robust_buffer_access = read_bool(&mut bytes)?;
        let entry_len = read_u32(&mut bytes)? as usize;
        if entry_len == 0 || entry_len > MAX_ENTRY_NAME_BYTES {
            return Err(ProtocolError::TooLarge("entry_point length out of bounds"));
        }
        let entry_bytes = read_slice(&mut bytes, entry_len)?;
        let entry_point = std::str::from_utf8(entry_bytes)
            .map_err(|_| ProtocolError::InvalidFormat("non-UTF8 entry_point"))?
            .to_string();
        let binding_count = read_u32(&mut bytes)? as usize;
        if binding_count > MAX_BINDINGS {
            return Err(ProtocolError::TooLarge("binding_count exceeds limit"));
        }
        let mut bindings = Vec::with_capacity(binding_count);
        for _ in 0..binding_count {
            bindings.push(BindingMap {
                set: read_u32(&mut bytes)?,
                binding: read_u32(&mut bytes)?,
                flat_slot: read_u32(&mut bytes)?,
                kind: read_u32(&mut bytes)?,
                sampler_slot: read_u32(&mut bytes)?,
            });
        }
        let spec_count = read_u32(&mut bytes)? as usize;
        if spec_count > MAX_SPEC_CONSTANTS {
            return Err(ProtocolError::TooLarge("spec_constant_count exceeds limit"));
        }
        let mut spec_constants = Vec::with_capacity(spec_count);
        for _ in 0..spec_count {
            spec_constants.push(read_u32(&mut bytes)?);
        }
        let spirv_len = read_u32(&mut bytes)? as usize;
        if spirv_len == 0 || !spirv_len.is_multiple_of(4) || spirv_len > MAX_SPIRV_BYTES {
            return Err(ProtocolError::TooLarge("spirv length out of bounds"));
        }
        let spirv = read_slice(&mut bytes, spirv_len)?.to_vec();
        if !bytes.is_empty() {
            return Err(ProtocolError::InvalidFormat("trailing bytes in request"));
        }
        let req = Self {
            abi_version,
            stage,
            entry_point,
            spirv,
            bindings,
            spec_constants,
            robust_buffer_access,
        };
        req.validate()?;
        Ok(req)
    }
}

impl CompiledShaderBlob {
    pub fn validate(&self, expected_stage: u32) -> Result<(), ProtocolError> {
        if self.abi_version != EXPECTED_ABI_VERSION {
            return Err(ProtocolError::InvalidMetadata("response ABI mismatch"));
        }
        if self.stage != expected_stage {
            return Err(ProtocolError::InvalidMetadata("response stage mismatch"));
        }
        if self.code.is_empty() || self.code.len() > MAX_CODE_DWORDS {
            return Err(ProtocolError::InvalidMetadata("invalid code_dwords length"));
        }
        if self.const_values.len() > MAX_CONST_VALUES {
            return Err(ProtocolError::TooLarge("too many const_values"));
        }
        let code_bytes = (self.code.len() as u64) * 4;
        if self.info_constant_data_offset != 0
            && (u64::from(self.info_size) > code_bytes
                || self.info_constant_data_offset > self.info_size)
        {
            return Err(ProtocolError::InvalidMetadata(
                "shader blob omits appended constant data",
            ));
        }
        if self.stage == STAGE_COMPUTE
            && !self.workgroup_size_variable
            && self.workgroup_size.contains(&0)
        {
            return Err(ProtocolError::InvalidMetadata(
                "compute shader has zero workgroup dimension",
            ));
        }
        if self.ubo_ranges.len() > MAX_UBO_RANGES {
            return Err(ProtocolError::TooLarge("too many UBO ranges"));
        }
        for r in &self.ubo_ranges {
            if !r.offset_bytes.is_multiple_of(16) {
                return Err(ProtocolError::InvalidMetadata(
                    "unaligned UBO range offset_bytes",
                ));
            }
        }
        if self.inputs.len() > MAX_SHADER_INPUTS {
            return Err(ProtocolError::TooLarge("too many shader inputs"));
        }
        if self.outputs.len() > MAX_SHADER_OUTPUTS {
            return Err(ProtocolError::TooLarge("too many shader outputs"));
        }
        let images = self.images;
        if (images.dims_mask | images.texture_mask) >> MAX_STORAGE_IMAGES != 0 {
            return Err(ProtocolError::InvalidMetadata("storage image mask exceeds limit"));
        }
        if images.dims_mask != 0 {
            if images.dims_offset_vec4.checked_add(images.dims_size_vec4)
                .is_none_or(|end| end > self.constlen)
                || images.dims_size_vec4 > (3 * MAX_STORAGE_IMAGES).div_ceil(4) as u32
            {
                return Err(ProtocolError::InvalidMetadata("invalid image dimensions allocation"));
            }
            for (i, offset) in images.dims_offsets.into_iter().enumerate() {
                if images.dims_mask & (1 << i) != 0
                    && offset.checked_add(3).is_none_or(|end| end > images.dims_size_vec4 * 4)
                {
                    return Err(ProtocolError::InvalidMetadata("image dimensions offset exceeds allocation"));
                }
            }
        }
        for (i, slot) in images.texture_slots.into_iter().enumerate() {
            if images.texture_mask & (1 << i) != 0 && slot >= 32 {
                return Err(ProtocolError::InvalidMetadata("image texture slot exceeds limit"));
            }
        }
        Ok(())
    }
}

impl CompileResponse {
    pub fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let mut out = Vec::new();
        match self {
            CompileResponse::Ok(blob) => {
                out.push(0);
                push_u32(&mut out, blob.abi_version);
                push_u32(&mut out, blob.stage);
                for dim in blob.workgroup_size {
                    push_u32(&mut out, dim);
                }
                push_bool(&mut out, blob.workgroup_size_variable);
                push_u32(&mut out, blob.const_base_vec4);
                push_u32(&mut out, blob.constlen);
                push_u32(&mut out, blob.instrlen);
                push_u32(&mut out, blob.max_reg);
                push_u32(&mut out, blob.max_half_reg);
                push_bool(&mut out, blob.double_threadsize);
                push_u32(&mut out, blob.branchstack);
                push_u32(&mut out, blob.local_invocation_regid);
                push_u32(&mut out, blob.workgroup_regid);
                push_u32(&mut out, blob.num_ssbos);
                push_u32(&mut out, blob.num_samplers);
                push_u32(&mut out, blob.num_textures);
                push_bool(&mut out, blob.has_ssbo);
                push_bool(&mut out, blob.bindless_ibo);
                push_u32(&mut out, blob.pvtmem_size);
                push_u32(&mut out, blob.shared_size);
                push_u32(&mut out, blob.info_size);
                push_u32(&mut out, blob.info_constant_data_offset);
                push_u32(&mut out, blob.info_sizedwords);
                push_u32(&mut out, blob.num_driver_params);
                push_u32(&mut out, blob.driver_params_offset_vec4);
                push_u32(&mut out, blob.driver_params_size_vec4);
                push_u32(&mut out, blob.subgroup_size);
                push_u32(&mut out, blob.num_ubos);
                push_u32(&mut out, blob.ubo_ptrs_offset_vec4);
                push_u32(&mut out, blob.ubo_ptrs_size_vec4);
                push_i32(&mut out, blob.consts_ubo_idx);
                push_u32(&mut out, blob.pos_regid);
                push_u32(&mut out, blob.psize_regid);
                push_u32(&mut out, blob.color0_regid);
                push_u32(&mut out, blob.vertex_id_regid);
                push_u32(&mut out, blob.color0_mrt);
                push_bool(&mut out, blob.writes_pos);
                push_bool(&mut out, blob.writes_psize);
                push_bool(&mut out, blob.frag_face);
                push_u32(&mut out, blob.fragcoord_compmask);
                push_bool(&mut out, blob.need_pixlod);
                push_bool(&mut out, blob.no_earlyz);
                push_bool(&mut out, blob.has_kill);
                push_u32(&mut out, blob.total_in);
                push_u32(&mut out, blob.images.dims_offset_vec4);
                push_u32(&mut out, blob.images.dims_size_vec4);
                push_u32(&mut out, blob.images.dims_mask);
                for offset in blob.images.dims_offsets {
                    push_u32(&mut out, offset);
                }
                push_u32(&mut out, blob.images.texture_mask);
                for slot in blob.images.texture_slots {
                    push_u32(&mut out, slot);
                }
                for extent in blob.ubo_extents {
                    push_u32(&mut out, extent);
                }
                push_u32(&mut out, blob.texture_slots_used);
                push_u32(&mut out, blob.sampler_slots_used);
                push_u32(&mut out, blob.ssbo_slots_used);

                push_u32(&mut out, blob.code.len() as u32);
                for &word in &blob.code {
                    push_u32(&mut out, word);
                }
                push_u32(&mut out, blob.const_values.len() as u32);
                for &word in &blob.const_values {
                    push_u32(&mut out, word);
                }
                push_u32(&mut out, blob.ubo_ranges.len() as u32);
                for r in &blob.ubo_ranges {
                    push_u32(&mut out, r.block);
                    push_u32(&mut out, r.offset_bytes);
                    push_u32(&mut out, r.start_bytes);
                    push_u32(&mut out, r.size_bytes);
                }
                push_u32(&mut out, blob.inputs.len() as u32);
                for i in &blob.inputs {
                    push_u32(&mut out, i.slot);
                    push_u32(&mut out, i.regid);
                    push_u32(&mut out, i.compmask);
                    push_u32(&mut out, i.inloc);
                    push_u32(&mut out, i.flags);
                }
                push_u32(&mut out, blob.outputs.len() as u32);
                for o in &blob.outputs {
                    push_u32(&mut out, o.slot);
                    push_u32(&mut out, o.regid);
                    push_u32(&mut out, o.flags);
                }
            }
            CompileResponse::Err { code, message } => {
                out.push(1);
                push_i32(&mut out, *code);
                let msg = &message.as_bytes()[..message.len().min(MAX_ERROR_BYTES)];
                push_u32(&mut out, msg.len() as u32);
                out.extend_from_slice(msg);
            }
        }
        if out.len() > MAX_RESPONSE_BYTES {
            return Err(ProtocolError::TooLarge("encoded response exceeds limit"));
        }
        Ok(out)
    }

    pub fn decode(mut bytes: &[u8]) -> Result<Self, ProtocolError> {
        let tag = *read_slice(&mut bytes, 1)?
            .first()
            .ok_or(ProtocolError::InvalidFormat("empty response"))?;
        let resp = match tag {
            0 => {
                let abi_version = read_u32(&mut bytes)?;
                let stage = read_u32(&mut bytes)?;
                let workgroup_size = [
                    read_u32(&mut bytes)?,
                    read_u32(&mut bytes)?,
                    read_u32(&mut bytes)?,
                ];
                let workgroup_size_variable = read_bool(&mut bytes)?;
                let const_base_vec4 = read_u32(&mut bytes)?;
                let constlen = read_u32(&mut bytes)?;
                let instrlen = read_u32(&mut bytes)?;
                let max_reg = read_u32(&mut bytes)?;
                let max_half_reg = read_u32(&mut bytes)?;
                let double_threadsize = read_bool(&mut bytes)?;
                let branchstack = read_u32(&mut bytes)?;
                let local_invocation_regid = read_u32(&mut bytes)?;
                let workgroup_regid = read_u32(&mut bytes)?;
                let num_ssbos = read_u32(&mut bytes)?;
                let num_samplers = read_u32(&mut bytes)?;
                let num_textures = read_u32(&mut bytes)?;
                let has_ssbo = read_bool(&mut bytes)?;
                let bindless_ibo = read_bool(&mut bytes)?;
                let pvtmem_size = read_u32(&mut bytes)?;
                let shared_size = read_u32(&mut bytes)?;
                let info_size = read_u32(&mut bytes)?;
                let info_constant_data_offset = read_u32(&mut bytes)?;
                let info_sizedwords = read_u32(&mut bytes)?;
                let num_driver_params = read_u32(&mut bytes)?;
                let driver_params_offset_vec4 = read_u32(&mut bytes)?;
                let driver_params_size_vec4 = read_u32(&mut bytes)?;
                let subgroup_size = read_u32(&mut bytes)?;
                let num_ubos = read_u32(&mut bytes)?;
                let ubo_ptrs_offset_vec4 = read_u32(&mut bytes)?;
                let ubo_ptrs_size_vec4 = read_u32(&mut bytes)?;
                let consts_ubo_idx = read_i32(&mut bytes)?;
                let pos_regid = read_u32(&mut bytes)?;
                let psize_regid = read_u32(&mut bytes)?;
                let color0_regid = read_u32(&mut bytes)?;
                let vertex_id_regid = read_u32(&mut bytes)?;
                let color0_mrt = read_u32(&mut bytes)?;
                let writes_pos = read_bool(&mut bytes)?;
                let writes_psize = read_bool(&mut bytes)?;
                let frag_face = read_bool(&mut bytes)?;
                let fragcoord_compmask = read_u32(&mut bytes)?;
                let need_pixlod = read_bool(&mut bytes)?;
                let no_earlyz = read_bool(&mut bytes)?;
                let has_kill = read_bool(&mut bytes)?;
                let total_in = read_u32(&mut bytes)?;
                let mut images = StorageImageState {
                    dims_offset_vec4: read_u32(&mut bytes)?,
                    dims_size_vec4: read_u32(&mut bytes)?,
                    dims_mask: read_u32(&mut bytes)?,
                    ..Default::default()
                };
                for offset in &mut images.dims_offsets {
                    *offset = read_u32(&mut bytes)?;
                }
                images.texture_mask = read_u32(&mut bytes)?;
                for slot in &mut images.texture_slots {
                    *slot = read_u32(&mut bytes)?;
                }
                let mut ubo_extents = [0; MAX_UBO_EXTENTS];
                for extent in &mut ubo_extents {
                    *extent = read_u32(&mut bytes)?;
                }
                let texture_slots_used = read_u32(&mut bytes)?;
                let sampler_slots_used = read_u32(&mut bytes)?;
                let ssbo_slots_used = read_u32(&mut bytes)?;

                let code_len = read_u32(&mut bytes)? as usize;
                if code_len > MAX_CODE_DWORDS {
                    return Err(ProtocolError::TooLarge("code_dwords exceeds limit"));
                }
                let mut code = Vec::with_capacity(code_len);
                for _ in 0..code_len {
                    code.push(read_u32(&mut bytes)?);
                }

                let const_len = read_u32(&mut bytes)? as usize;
                if const_len > MAX_CONST_VALUES {
                    return Err(ProtocolError::TooLarge("const_values exceeds limit"));
                }
                let mut const_values = Vec::with_capacity(const_len);
                for _ in 0..const_len {
                    const_values.push(read_u32(&mut bytes)?);
                }

                let range_count = read_u32(&mut bytes)? as usize;
                if range_count > MAX_UBO_RANGES {
                    return Err(ProtocolError::TooLarge("ubo_ranges exceeds limit"));
                }
                let mut ubo_ranges = Vec::with_capacity(range_count);
                for _ in 0..range_count {
                    ubo_ranges.push(UboRange {
                        block: read_u32(&mut bytes)?,
                        offset_bytes: read_u32(&mut bytes)?,
                        start_bytes: read_u32(&mut bytes)?,
                        size_bytes: read_u32(&mut bytes)?,
                    });
                }

                let input_count = read_u32(&mut bytes)? as usize;
                if input_count > MAX_SHADER_INPUTS {
                    return Err(ProtocolError::TooLarge("inputs exceeds limit"));
                }
                let mut inputs = Vec::with_capacity(input_count);
                for _ in 0..input_count {
                    inputs.push(ShaderInput {
                        slot: read_u32(&mut bytes)?,
                        regid: read_u32(&mut bytes)?,
                        compmask: read_u32(&mut bytes)?,
                        inloc: read_u32(&mut bytes)?,
                        flags: read_u32(&mut bytes)?,
                    });
                }

                let output_count = read_u32(&mut bytes)? as usize;
                if output_count > MAX_SHADER_OUTPUTS {
                    return Err(ProtocolError::TooLarge("outputs exceeds limit"));
                }
                let mut outputs = Vec::with_capacity(output_count);
                for _ in 0..output_count {
                    outputs.push(ShaderOutput {
                        slot: read_u32(&mut bytes)?,
                        regid: read_u32(&mut bytes)?,
                        flags: read_u32(&mut bytes)?,
                    });
                }

                CompileResponse::Ok(Box::new(CompiledShaderBlob {
                    abi_version,
                    stage,
                    code,
                    workgroup_size,
                    workgroup_size_variable,
                    const_base_vec4,
                    const_values,
                    constlen,
                    instrlen,
                    max_reg,
                    max_half_reg,
                    double_threadsize,
                    branchstack,
                    local_invocation_regid,
                    workgroup_regid,
                    num_ssbos,
                    num_samplers,
                    num_textures,
                    has_ssbo,
                    bindless_ibo,
                    pvtmem_size,
                    shared_size,
                    info_size,
                    info_constant_data_offset,
                    info_sizedwords,
                    num_driver_params,
                    driver_params_offset_vec4,
                    driver_params_size_vec4,
                    subgroup_size,
                    num_ubos,
                    ubo_ptrs_offset_vec4,
                    ubo_ptrs_size_vec4,
                    consts_ubo_idx,
                    ubo_ranges,
                    pos_regid,
                    psize_regid,
                    color0_regid,
                    vertex_id_regid,
                    color0_mrt,
                    writes_pos,
                    writes_psize,
                    frag_face,
                    fragcoord_compmask,
                    need_pixlod,
                    no_earlyz,
                    has_kill,
                    total_in,
                    inputs,
                    outputs,
                    images,
                    ubo_extents,
                    texture_slots_used,
                    sampler_slots_used,
                    ssbo_slots_used,
                }))
            }
            1 => {
                let code = read_i32(&mut bytes)?;
                let msg_len = read_u32(&mut bytes)? as usize;
                if msg_len > MAX_ERROR_BYTES {
                    return Err(ProtocolError::TooLarge("error message exceeds limit"));
                }
                let msg_bytes = read_slice(&mut bytes, msg_len)?;
                let message = String::from_utf8_lossy(msg_bytes).into_owned();
                CompileResponse::Err { code, message }
            }
            _ => return Err(ProtocolError::InvalidFormat("unknown response tag")),
        };
        if !bytes.is_empty() {
            return Err(ProtocolError::InvalidFormat("trailing bytes in response"));
        }
        Ok(resp)
    }
}

pub fn write_frame<W: Write>(writer: &mut W, payload: &[u8]) -> Result<(), ProtocolError> {
    let len = u32::try_from(payload.len())
        .map_err(|_| ProtocolError::TooLarge("frame length overflow"))?;
    writer.write_all(&MAGIC)?;
    writer.write_all(&PROTOCOL_VERSION.to_le_bytes())?;
    writer.write_all(&len.to_le_bytes())?;
    writer.write_all(payload)?;
    writer.flush()?;
    Ok(())
}

pub fn read_frame<R: Read>(reader: &mut R, max_bytes: usize) -> Result<Vec<u8>, ProtocolError> {
    let mut header = [0u8; 12];
    reader.read_exact(&mut header)?;
    if header[0..4] != MAGIC {
        return Err(ProtocolError::InvalidFormat("bad frame magic"));
    }
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    if version != PROTOCOL_VERSION {
        return Err(ProtocolError::InvalidFormat("unsupported protocol version"));
    }
    let len = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
    if len == 0 || len > max_bytes {
        return Err(ProtocolError::TooLarge("frame payload length out of bounds"));
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload)?;
    Ok(payload)
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_bool(out: &mut Vec<u8>, v: bool) {
    out.push(u8::from(v));
}

fn read_u32(bytes: &mut &[u8]) -> Result<u32, ProtocolError> {
    let slice = read_slice(bytes, 4)?;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

fn read_i32(bytes: &mut &[u8]) -> Result<i32, ProtocolError> {
    let slice = read_slice(bytes, 4)?;
    Ok(i32::from_le_bytes(slice.try_into().unwrap()))
}

fn read_bool(bytes: &mut &[u8]) -> Result<bool, ProtocolError> {
    let b = *read_slice(bytes, 1)?
        .first()
        .ok_or(ProtocolError::InvalidFormat("unexpected EOF in bool"))?;
    match b {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(ProtocolError::InvalidFormat("non-boolean byte")),
    }
}

fn read_slice<'a>(bytes: &mut &'a [u8], len: usize) -> Result<&'a [u8], ProtocolError> {
    if bytes.len() < len {
        return Err(ProtocolError::InvalidFormat("unexpected EOF in frame"));
    }
    let (head, tail) = bytes.split_at(len);
    *bytes = tail;
    Ok(head)
}
