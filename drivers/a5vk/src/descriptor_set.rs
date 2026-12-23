//! Descriptor sets as one flat array.
//!
//! A slot is the position of a descriptor when the bindings of the layout are
//! put one after the other. A write that continues in the next binding is
//! therefore one range of slots.
//!
//! Each slot also has its descriptor in the form that a draw needs. This is
//! made when the descriptor is written, not at each draw.

use ash::vk::{self, Handle};
use std::ops::Range;
use std::sync::Arc;

/// Bindings in ascending order, each with at least one descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DescriptorLayout {
    pub bindings: Vec<LayoutBinding>,
    /// The fixed sampler of each slot, or 0. Empty if the layout has none.
    immutable_samplers: Vec<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct LayoutBinding {
    pub binding: u32,
    pub ty: vk::DescriptorType,
    pub count: u32,
    pub stages: vk::ShaderStageFlags,
}

impl std::fmt::Debug for LayoutBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayoutBinding")
            .field("binding", &self.binding)
            .field("ty", &self.ty.as_raw())
            .field("count", &self.count)
            .field("stages", &self.stages.as_raw())
            .finish()
    }
}

impl From<Vec<LayoutBinding>> for DescriptorLayout {
    fn from(bindings: Vec<LayoutBinding>) -> Self {
        Self { bindings, immutable_samplers: Vec::new() }
    }
}

impl DescriptorLayout {
    /// `bindings` can have any order. Each has its immutable samplers, one for
    /// each descriptor, or none.
    pub fn new(mut bindings: Vec<(LayoutBinding, Vec<u64>)>) -> Self {
        bindings.sort_unstable_by_key(|(b, _)| b.binding);
        let mut immutable_samplers = Vec::new();
        if bindings.iter().any(|(_, samplers)| !samplers.is_empty()) {
            for (b, samplers) in &bindings {
                let end = immutable_samplers.len() + b.count as usize;
                immutable_samplers.extend_from_slice(samplers);
                immutable_samplers.resize(end, 0);
            }
        }
        Self { bindings: bindings.into_iter().map(|(b, _)| b).collect(), immutable_samplers }
    }

    fn immutable_sampler(&self, slot: usize) -> Option<u64> {
        self.immutable_samplers.get(slot).copied().filter(|sampler| *sampler != 0)
    }

    /// The slots with a dynamic offset, in the order of the offsets.
    pub fn dynamic_slots(&self) -> impl Iterator<Item = usize> + '_ {
        self.bindings.iter().scan(0usize, |next, b| {
            let first = *next;
            *next += b.count as usize;
            Some((b.ty, first..*next))
        }).filter(|(ty, _)| matches!(*ty,
            vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC))
        .flat_map(|(_, slots)| slots)
    }

    fn slot_count(&self) -> usize {
        self.bindings.iter().map(|b| b.count as usize).sum()
    }

    fn slot(&self, binding: u32, element: u32) -> Option<usize> {
        let mut first = 0usize;
        for b in &self.bindings {
            if b.binding == binding {
                return (element < b.count).then(|| first + element as usize);
            }
            first += b.count as usize;
        }
        None
    }

    /// The slots of a write or copy. It can continue in the next bindings
    /// while they have the same type. The range is shorter than `count` if
    /// those bindings end first.
    fn slots(&self, binding: u32, element: u32, count: u32) -> Range<usize> {
        let Some(at) = self.bindings.iter().position(|b| b.binding == binding) else {
            return 0..0;
        };
        let first: usize = self.bindings[..at].iter().map(|b| b.count as usize).sum();
        let ty = self.bindings[at].ty;
        // An element past the end of the first binding starts at the next one.
        let start = first + element.min(self.bindings[at].count) as usize;
        let end = first + self.bindings[at..].iter().take_while(|b| b.ty == ty)
            .map(|b| b.count as usize).sum::<usize>();
        start..end.min(start.saturating_add(count as usize))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferBinding {
    pub buffer: u64,
    pub offset: u64,
    pub range: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ImageBinding {
    pub image_view: u64,
    pub sampler: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Descriptor {
    #[default]
    Empty,
    Buffer(BufferBinding),
    Image(ImageBinding),
    TexelView(u64),
}

/// A buffer range, before a dynamic offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EncodedBuffer {
    pub memory_id: u64,
    pub memory_offset: u64,
    pub gpu_addr: u64,
    /// `None` is the rest of the buffer.
    pub range: Option<u64>,
    /// The size of the buffer from the offset of the descriptor.
    pub available: u64,
}

impl EncodedBuffer {
    /// The size of the range at a dynamic offset, or `None` if it is empty or
    /// not in the buffer.
    pub fn size_at(&self, dynamic_offset: u64) -> Option<u64> {
        let rest = self.available.checked_sub(dynamic_offset)?;
        let size = self.range.unwrap_or(rest);
        (size != 0 && size <= rest).then_some(size)
    }
}

/// The words of a texture and the memory that they point to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EncodedTexture {
    pub words: [u32; 12],
    pub memory_id: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EncodedTexelView {
    pub buffer: EncodedBuffer,
    /// `vk::BufferUsageFlags` of the buffer.
    pub usage: vk::Flags,
    pub words: Result<[u32; 12], vk::Result>,
}

/// A descriptor in the form that a draw needs. An error is a result only when
/// a shader uses the descriptor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Encoded {
    #[default]
    Empty,
    Buffer(Result<EncodedBuffer, vk::Result>),
    Image { texture: Result<EncodedTexture, vk::Result>, sampler: Result<[u32; 4], vk::Result> },
    TexelView(Result<EncodedTexelView, vk::Result>),
}

#[derive(Clone, Debug)]
pub(crate) struct DescriptorSet {
    pub layout: Arc<DescriptorLayout>,
    slots: Vec<Descriptor>,
    encoded: Vec<Encoded>,
}

impl DescriptorSet {
    /// An empty set. The application chooses the size, so a failed allocation
    /// is an error and not an abort.
    pub fn new(layout: Arc<DescriptorLayout>) -> Result<Self, vk::Result> {
        let count = layout.slot_count();
        let mut slots = Vec::new();
        slots.try_reserve_exact(count).map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;
        slots.resize(count, Descriptor::Empty);
        let mut encoded = Vec::new();
        encoded.try_reserve_exact(count).map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;
        encoded.resize(count, Encoded::Empty);
        // An immutable sampler without an image is valid without a write.
        let mut first = 0;
        for b in &layout.bindings {
            let end = first + b.count as usize;
            if b.ty == vk::DescriptorType::SAMPLER {
                for slot in first..end {
                    if let Some(sampler) = layout.immutable_sampler(slot) {
                        slots[slot] = Descriptor::Image(ImageBinding { image_view: 0, sampler });
                    }
                }
            }
            first = end;
        }
        Ok(Self { layout, slots, encoded })
    }

    /// Encode the immutable samplers of a new set, which need no write.
    pub fn encode_immutable(&mut self, encode: impl Fn(Descriptor) -> Encoded) {
        if !self.layout.immutable_samplers.is_empty() {
            self.encode(0..self.slots.len(), encode);
        }
    }

    /// Encode the descriptors of a write or copy.
    pub fn encode(&mut self, range: Range<usize>, encode: impl Fn(Descriptor) -> Encoded) {
        for (encoded, slot) in self.encoded[range.clone()].iter_mut().zip(&self.slots[range]) {
            *encoded = encode(*slot);
        }
    }

    pub fn encoded(&self, slot: usize) -> &Encoded {
        self.encoded.get(slot).unwrap_or(&Encoded::Empty)
    }

    fn get(&self, binding: u32, element: u32) -> Descriptor {
        self.layout.slot(binding, element).map_or(Descriptor::Empty, |slot| self.slots[slot])
    }

    #[cfg(test)]
    pub fn buffer(&self, binding: u32, element: u32) -> Option<BufferBinding> {
        match self.get(binding, element) {
            Descriptor::Buffer(buffer) => Some(buffer),
            _ => None,
        }
    }

    pub fn image(&self, binding: u32, element: u32) -> Option<ImageBinding> {
        match self.get(binding, element) {
            Descriptor::Image(image) => Some(image),
            _ => None,
        }
    }

    #[cfg(test)]
    pub fn texel_view(&self, binding: u32, element: u32) -> Option<u64> {
        match self.get(binding, element) {
            Descriptor::TexelView(view) => Some(view),
            _ => None,
        }
    }

    /// Apply one write and return its slots, which then need `encode`.
    ///
    /// # Safety
    /// The array of `write` for its descriptor type must be null or have
    /// `descriptor_count` valid elements.
    pub unsafe fn write(&mut self, write: &vk::WriteDescriptorSet<'_>) -> Range<usize> {
        let range = self.layout.slots(write.dst_binding, write.dst_array_element, write.descriptor_count);
        let first = range.start;
        let slots = &mut self.slots[range.clone()];
        match write.descriptor_type {
            vk::DescriptorType::UNIFORM_BUFFER
            | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
            | vk::DescriptorType::STORAGE_BUFFER
            | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC if !write.p_buffer_info.is_null() => {
                for (i, slot) in slots.iter_mut().enumerate() {
                    let info = &*write.p_buffer_info.add(i);
                    *slot = Descriptor::Buffer(BufferBinding {
                        buffer: info.buffer.as_raw(),
                        offset: info.offset,
                        range: info.range,
                    });
                }
            }
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER
            | vk::DescriptorType::STORAGE_TEXEL_BUFFER if !write.p_texel_buffer_view.is_null() => {
                for (i, slot) in slots.iter_mut().enumerate() {
                    *slot = Descriptor::TexelView((*write.p_texel_buffer_view.add(i)).as_raw());
                }
            }
            vk::DescriptorType::SAMPLED_IMAGE
            | vk::DescriptorType::INPUT_ATTACHMENT
            | vk::DescriptorType::STORAGE_IMAGE
            | vk::DescriptorType::SAMPLER
            | vk::DescriptorType::COMBINED_IMAGE_SAMPLER if !write.p_image_info.is_null() => {
                for (i, slot) in slots.iter_mut().enumerate() {
                    let info = &*write.p_image_info.add(i);
                    *slot = Descriptor::Image(ImageBinding {
                        image_view: info.image_view.as_raw(),
                        sampler: self.layout.immutable_sampler(first + i).unwrap_or(info.sampler.as_raw()),
                    });
                }
            }
            _ => {}
        }
        range
    }

    /// The source of a copy, also its empty descriptors. It is a snapshot,
    /// because source and destination can be the same set.
    pub fn snapshot(&self, copy: &vk::CopyDescriptorSet<'_>) -> DescriptorValues {
        let range = self.layout.slots(copy.src_binding, copy.src_array_element, copy.descriptor_count);
        DescriptorValues(self.slots[range].to_vec())
    }

    /// Write the values of a copy and return its slots, which then need `encode`.
    pub fn paste(&mut self, copy: &vk::CopyDescriptorSet<'_>, values: &DescriptorValues) -> Range<usize> {
        let range = self.layout.slots(copy.dst_binding, copy.dst_array_element, copy.descriptor_count);
        for (slot, value) in range.clone().zip(&values.0) {
            self.slots[slot] = match (*value, self.layout.immutable_sampler(slot)) {
                (Descriptor::Image(image), Some(sampler)) => Descriptor::Image(ImageBinding { sampler, ..image }),
                (value, _) => value,
            };
        }
        range
    }
}

pub(crate) struct DescriptorValues(Vec<Descriptor>);

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const TYPES: [vk::DescriptorType; 3] = [
        vk::DescriptorType::UNIFORM_BUFFER,
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    ];

    fn layout(bindings: &[(u32, usize, u32)]) -> Arc<DescriptorLayout> {
        Arc::new(bindings.iter().map(|&(binding, ty, count)| LayoutBinding {
            binding, ty: TYPES[ty], count, stages: vk::ShaderStageFlags::ALL,
        }).collect::<Vec<_>>().into())
    }

    /// The keys that the map-based sets used before 2026-12-22.
    fn reference_keys(layout: &DescriptorLayout, binding: u32, element: u32, count: u32) -> Vec<(u32, u32)> {
        let mut bindings = layout.bindings.iter().skip_while(|b| b.binding < binding).peekable();
        let Some(first) = bindings.peek().filter(|b| b.binding == binding) else {
            return Vec::new();
        };
        let ty = first.ty;
        let mut keys = Vec::new();
        for b in bindings.take_while(|b| b.ty == ty) {
            let start = if b.binding == binding { element } else { 0 };
            for i in start..b.count {
                if keys.len() == count as usize {
                    return keys;
                }
                keys.push((b.binding, i));
            }
        }
        keys
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, limit: u32) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) % u64::from(limit)) as u32
        }
    }

    #[test]
    fn random_writes_and_copies_match_a_map() {
        let mut random = Random(1);
        for _ in 0..500 {
            let mut bindings = Vec::new();
            let mut number = 0;
            for _ in 0..1 + random.below(6) {
                number += 1 + random.below(3);
                bindings.push((number, random.below(2) as usize, 1 + random.below(4)));
            }
            let layout = layout(&bindings);
            let mut set = DescriptorSet::new(layout.clone()).unwrap();
            let mut map: HashMap<(u32, u32), Descriptor> = HashMap::new();
            for step in 1..60u64 {
                // Also bindings and elements that do not exist.
                let (binding, element, count) = (random.below(number + 2), random.below(5), random.below(8));
                let keys = reference_keys(&layout, binding, element, count);
                if random.below(3) == 0 {
                    let source = (random.below(number + 2), random.below(5));
                    let copy = vk::CopyDescriptorSet::default()
                        .src_binding(source.0).src_array_element(source.1)
                        .dst_binding(binding).dst_array_element(element).descriptor_count(count);
                    let values: Vec<_> = reference_keys(&layout, source.0, source.1, count).iter()
                        .map(|key| map.get(key).copied().unwrap_or_default()).collect();
                    for (key, value) in keys.into_iter().zip(values) {
                        map.insert(key, value);
                    }
                    let values = set.snapshot(&copy);
                    set.paste(&copy, &values);
                    continue;
                }
                let Some(ty) = layout.bindings.iter().find(|b| b.binding == binding).map(|b| b.ty) else {
                    let info = [vk::DescriptorBufferInfo::default(); 8];
                    let mut write = vk::WriteDescriptorSet::default().dst_binding(binding)
                        .descriptor_type(TYPES[0]).buffer_info(&info);
                    write.descriptor_count = count;
                    unsafe { set.write(&write) };
                    continue;
                };
                let handle = |i: usize| step * 100 + i as u64;
                let buffers: [_; 8] = std::array::from_fn(|i| vk::DescriptorBufferInfo::default()
                    .buffer(vk::Buffer::from_raw(handle(i))).offset(step).range(i as u64));
                let images: [_; 8] = std::array::from_fn(|i| vk::DescriptorImageInfo::default()
                    .image_view(vk::ImageView::from_raw(handle(i))).sampler(vk::Sampler::from_raw(step)));
                let mut write = vk::WriteDescriptorSet::default()
                    .dst_binding(binding).dst_array_element(element).descriptor_type(ty)
                    .buffer_info(&buffers).image_info(&images);
                write.descriptor_count = count;
                for (i, key) in keys.into_iter().enumerate() {
                    map.insert(key, if ty == TYPES[0] {
                        Descriptor::Buffer(BufferBinding { buffer: handle(i), offset: step, range: i as u64 })
                    } else {
                        Descriptor::Image(ImageBinding { image_view: handle(i), sampler: step })
                    });
                }
                unsafe { set.write(&write) };
            }
            for binding in 0..number + 2 {
                for element in 0..6 {
                    assert_eq!(set.get(binding, element),
                        map.get(&(binding, element)).copied().unwrap_or_default(),
                        "{bindings:?} binding {binding} element {element}");
                }
            }
        }
    }

    #[test]
    fn a_copy_inside_one_set_reads_the_old_values() {
        let views: Vec<_> = (1..=4).map(vk::BufferView::from_raw).collect();
        let mut set = DescriptorSet::new(layout(&[(0, 2, 4)])).unwrap();
        let write = vk::WriteDescriptorSet::default().descriptor_type(TYPES[2]).texel_buffer_view(&views);
        unsafe { set.write(&write) };
        let copy = vk::CopyDescriptorSet::default().dst_array_element(1).descriptor_count(3);
        let values = set.snapshot(&copy);
        set.paste(&copy, &values);
        let result: Vec<_> = (0..4).map(|element| set.texel_view(0, element).unwrap()).collect();
        assert_eq!(result, [1, 1, 2, 3]);
    }

    #[test]
    fn a_dynamic_offset_moves_a_range_inside_its_buffer() {
        let buffer = |range| EncodedBuffer { memory_id: 1, memory_offset: 0, gpu_addr: 0, range, available: 256 };
        assert_eq!(buffer(Some(64)).size_at(192), Some(64));
        assert_eq!(buffer(Some(64)).size_at(193), None);
        assert_eq!(buffer(None).size_at(192), Some(64));
        assert_eq!(buffer(None).size_at(256), None);
        assert_eq!(buffer(None).size_at(257), None);
    }

    #[test]
    fn dynamic_offsets_belong_to_slots() {
        let binding = |binding, ty, count| LayoutBinding { binding, ty, count, stages: vk::ShaderStageFlags::ALL };
        let layout = DescriptorLayout::from(vec![
            binding(0, vk::DescriptorType::UNIFORM_BUFFER, 2),
            binding(1, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, 2),
            binding(4, vk::DescriptorType::SAMPLER, 1),
            binding(5, vk::DescriptorType::STORAGE_BUFFER_DYNAMIC, 1),
        ]);
        assert_eq!(layout.dynamic_slots().collect::<Vec<_>>(), [2, 3, 5]);
    }

    #[test]
    fn only_written_slots_are_encoded() {
        let mark = |descriptor| match descriptor {
            Descriptor::Empty => Encoded::Empty,
            _ => Encoded::Buffer(Err(vk::Result::ERROR_UNKNOWN)),
        };
        let mut set = DescriptorSet::new(layout(&[(0, 0, 3)])).unwrap();
        let info = [vk::DescriptorBufferInfo::default()];
        let write = vk::WriteDescriptorSet::default().dst_array_element(1).descriptor_type(TYPES[0]).buffer_info(&info);
        let range = unsafe { set.write(&write) };
        assert_eq!(range, 1..2);
        set.encode(range, mark);
        let written: Vec<_> = (0..4).map(|slot| *set.encoded(slot) != Encoded::Empty).collect();
        assert_eq!(written, [false, true, false, false]);
    }

    #[test]
    fn slot_positions_do_not_overflow() {
        let huge = layout(&[(0, 0, u32::MAX), (1, 0, u32::MAX)]);
        assert_eq!(huge.slot_count(), 2 * u32::MAX as usize);
        assert_eq!(huge.slots(0, 7, u32::MAX), 7..7 + u32::MAX as usize);
    }

    #[test]
    fn null_arrays_change_nothing() {
        let mut set = DescriptorSet::new(layout(&[(0, 0, 1)])).unwrap();
        let mut write = vk::WriteDescriptorSet::default().descriptor_type(TYPES[0]);
        write.descriptor_count = 1;
        unsafe { set.write(&write) };
        assert_eq!(set.buffer(0, 0), None);
    }

    #[test]
    fn writes_and_copies_keep_immutable_samplers() {
        let binding = |binding, ty, count| LayoutBinding { binding, ty, count, stages: vk::ShaderStageFlags::ALL };
        let combined = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        // Not in ascending order, as an application can give them.
        let fixed = Arc::new(DescriptorLayout::new(vec![
            (binding(7, vk::DescriptorType::SAMPLER, 1), vec![70]),
            (binding(3, combined, 2), vec![30, 31]),
            (binding(1, combined, 1), vec![]),
        ]));
        let image = |set: &DescriptorSet, binding, element| set.image(binding, element).map(|i| (i.image_view, i.sampler));
        let mut set = DescriptorSet::new(fixed).unwrap();
        assert_eq!(image(&set, 7, 0), Some((0, 70)));
        assert_eq!(image(&set, 3, 0), None);

        let info = |view, sampler| vk::DescriptorImageInfo::default()
            .image_view(vk::ImageView::from_raw(view)).sampler(vk::Sampler::from_raw(sampler));
        // Three descriptors: binding 1, which has no fixed sampler, then binding 3.
        let infos = [info(1, 11), info(2, 0), info(3, 99)];
        unsafe { set.write(&vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(combined).image_info(&infos)) };
        assert_eq!(image(&set, 1, 0), Some((1, 11)));
        assert_eq!(image(&set, 3, 0), Some((2, 30)));
        assert_eq!(image(&set, 3, 1), Some((3, 31)));

        let copy = vk::CopyDescriptorSet::default().src_binding(1).dst_binding(3).dst_array_element(1).descriptor_count(1);
        let values = set.snapshot(&copy);
        set.paste(&copy, &values);
        assert_eq!(image(&set, 3, 1), Some((1, 31)));
    }
}
