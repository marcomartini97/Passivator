//! The subset of SPIR-V 1.0 used by the shared kernels. No shader compiler at build or run time.
//! Each expression appends an instruction and returns its typed result. Constants go into
//! a separate section, including those first used in a loop.
use super::math::Real;
use std::{cell::{Cell, RefCell}, collections::BTreeMap, ops};

pub(super) const LANES: u32 = super::portable::LANES as u32;
pub(super) const BINDINGS: usize = 4;
/// At most 32, the 128 bytes that every Vulkan device has.
pub(super) const PARAMS: usize = 20;

// Fixed IDs in the interface shared by every compute pipeline. Results start after MAIN.
const GLSL: u32 = 1;
const VOID: u32 = 2;
const BOOL: u32 = 3;
const UINT: u32 = 4;
const FLOAT: u32 = 5;
const VEC3U: u32 = 6;
const VEC2F: u32 = 7;
const FUNCTION: u32 = 8;
const INPUT_VEC: u32 = 9;
const INPUT_UINT: u32 = 10;
const GROUP: u32 = 11;
const LANE: u32 = 12;
const WORDS: u32 = 13;
const STORAGE: u32 = 14;
const STORAGE_PTR: u32 = 15;
const WORD_PTR: u32 = 16;
const BUFFERS: [u32; BINDINGS] = [17, 18, 19, 20];
const PUSH: u32 = 21;
const PUSH_PTR: u32 = 22;
const PARAM_PTR: u32 = 23;
const PARAMETERS: u32 = 24;
const COUNT: u32 = 25;
const SCRATCH: u32 = 26;
const SCRATCH_PTR: u32 = 27;
const ELEMENT_PTR: u32 = 28;
const SHARED: u32 = 29;
const INT: u32 = 30;
const HALF: u32 = 31;
const COUNT_HALF: u32 = 32;
const SCRATCH_HALF: u32 = 33;
const SCRATCH_HALF_PTR: u32 = 34;
const HALF_PTR: u32 = 35;
const SHARED_HALF: u32 = 36;
const COOP_A: u32 = 37;
const COOP_B: u32 = 38;
const COOP_C: u32 = 39;
const COOP_ZERO: u32 = 40;
const VEC2H: u32 = 41;
const FAR_PTR: u32 = 42;
const FAR_WORD_PTR: u32 = 43;
const VEC2U: u32 = 44;
const MAIN: u32 = 45;

fn instruction(code: &mut Vec<u32>, op: u32, operands: &[u32]) {
    code.push(((1 + operands.len() as u32) << 16) | op);
    code.extend_from_slice(operands);
}

fn string_words(s: &[u8]) -> Vec<u32> {
    let mut bytes = s.to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

pub(super) struct Module {
    shuffle: bool,
    dot4: bool,
    coop: bool,
    /// The pointer that stands for binding 1, once `reach` made one.
    far: Cell<Option<u32>>,
    next: Cell<u32>,
    block: Cell<u32>,
    constants: RefCell<BTreeMap<(u32, u32), u32>>,
    body: RefCell<Vec<u32>>,
}

#[derive(Clone, Copy)]
pub(super) struct Index<'a>(&'a Module, u32);
#[derive(Clone, Copy)]
pub(super) struct Float<'a>(&'a Module, u32);
#[derive(Clone, Copy)]
pub(super) struct Coop<'a>(std::marker::PhantomData<&'a Module>, u32);

impl Module {
    pub fn with_caps(shuffle: bool, dot4: bool, coop: bool) -> Self {
        let m = Self {
            shuffle,
            dot4,
            coop,
            far: Cell::new(None),
            next: Cell::new(MAIN + 1),
            block: Cell::new(0),
            constants: RefCell::default(),
            body: RefCell::default(),
        };
        if coop {
            for v in [0, 1, 2, 3, 16] {
                let _ = m.u(v);
            }
        }
        m.emit(54, &[VOID, MAIN, 0, FUNCTION]); // OpFunction
        m.label(m.id());
        m
    }

    pub fn finish(self) -> Vec<u32> {
        self.finish_group(LANES, LANES * 2)
    }

    pub fn finish_group(self, lanes: u32, scratch: u32) -> Vec<u32> {
        self.finish_coop(lanes, scratch, 0)
    }

    pub fn finish_coop(self, lanes: u32, scratch: u32, half_scratch: u32) -> Vec<u32> {
        self.emit(253, &[]); // OpReturn
        self.emit(56, &[]); // OpFunctionEnd
        let version = if self.dot4 || self.coop {
            0x0001_0600
        } else if self.shuffle {
            0x0001_0300
        } else {
            0x0001_0000
        };
        let mut words = vec![0x0723_0203, version, 0, self.next.get(), 0];
        let mut op = |code, args: &[u32]| instruction(&mut words, code, args);
        op(17, &[1]); // Shader
        if self.shuffle {
            op(17, &[61]); // GroupNonUniform
            op(17, &[65]); // GroupNonUniformShuffle
        }
        if self.dot4 {
            op(17, &[6019]); // DotProduct
            op(17, &[6018]); // DotProductInput4x8BitPacked
        }
        if self.coop {
            op(17, &[9]); // Float16
            op(17, &[5345]); // VulkanMemoryModel
            op(17, &[6022]); // CooperativeMatrixKHR
            op(10, &string_words(b"SPV_KHR_cooperative_matrix"));
        }
        let far = self.far.get().is_some();
        if far {
            op(17, &[5347]); // PhysicalStorageBufferAddresses
            op(10, &string_words(b"SPV_KHR_physical_storage_buffer"));
        }
        op(11, &[GLSL, 0x4c53_4c47, 0x6474_732e, 0x3035_342e, 0]); // GLSL.std.450
        op(14, &[if far { 5348 } else { 0 }, if self.coop { 3 } else { 1 }]); // PhysicalStorageBuffer64 or Logical, Vulkan or GLSL450
        if version >= 0x0001_0400 {
            let mut iface = vec![5, MAIN, 0x6e69_616d, 0, GROUP, LANE, PARAMETERS, SHARED];
            iface.extend_from_slice(&BUFFERS);
            if self.coop {
                iface.push(SHARED_HALF);
            }
            op(15, &iface);
        } else {
            op(15, &[5, MAIN, 0x6e69_616d, 0, GROUP, LANE]); // GLCompute, "main"
        }
        op(16, &[MAIN, 17, lanes, 1, 1]); // LocalSize

        op(71, &[GROUP, 11, 26]); // BuiltIn WorkgroupId
        op(71, &[LANE, 11, 29]); // BuiltIn LocalInvocationIndex
        op(71, &[WORDS, 6, 4]); // ArrayStride
        let storage_class = if version >= 0x0001_0300 { 12 } else { 2 }; // StorageBuffer vs Uniform
        op(71, &[STORAGE, if version >= 0x0001_0300 { 2 } else { 3 }]); // Block vs BufferBlock
        op(72, &[STORAGE, 0, 35, 0]); // Offset
        for (binding, id) in BUFFERS.into_iter().enumerate() {
            op(71, &[id, 34, 0]); // DescriptorSet
            op(71, &[id, 33, binding as u32]); // Binding
        }
        op(71, &[PUSH, 2]); // Block
        for i in 0..PARAMS as u32 {
            op(72, &[PUSH, i, 35, i * 4]);
        }

        op(19, &[VOID]);
        op(20, &[BOOL]);
        op(21, &[UINT, 32, 0]);
        op(21, &[INT, 32, 1]);
        op(22, &[FLOAT, 32]);
        op(23, &[VEC3U, UINT, 3]);
        op(23, &[VEC2F, FLOAT, 2]);
        op(33, &[FUNCTION, VOID]);
        op(32, &[INPUT_VEC, 1, VEC3U]);
        op(32, &[INPUT_UINT, 1, UINT]);
        op(29, &[WORDS, UINT]); // Runtime array of 32-bit words, also for packed weights.
        op(30, &[STORAGE, WORDS]);
        op(32, &[STORAGE_PTR, storage_class, STORAGE]);
        op(32, &[WORD_PTR, storage_class, UINT]);
        if far {
            op(32, &[FAR_PTR, 5349, STORAGE]); // PhysicalStorageBuffer
            op(32, &[FAR_WORD_PTR, 5349, UINT]);
            op(23, &[VEC2U, UINT, 2]);
        }
        let mut push = [UINT; PARAMS + 1];
        push[0] = PUSH;
        op(30, &push);
        op(32, &[PUSH_PTR, 9, PUSH]);
        op(32, &[PARAM_PTR, 9, UINT]);
        op(43, &[UINT, COUNT, scratch]);
        op(28, &[SCRATCH, FLOAT, COUNT]);
        op(32, &[SCRATCH_PTR, 4, SCRATCH]);
        op(32, &[ELEMENT_PTR, 4, FLOAT]);
        if self.coop {
            op(22, &[HALF, 16]);
            op(23, &[VEC2H, HALF, 2]);
            op(43, &[UINT, COUNT_HALF, half_scratch.max(1)]);
            op(28, &[SCRATCH_HALF, HALF, COUNT_HALF]);
            op(32, &[SCRATCH_HALF_PTR, 4, SCRATCH_HALF]);
            op(32, &[HALF_PTR, 4, HALF]);
        }
        let constants = self.constants.into_inner();
        for (&(ty, bits), &id) in &constants {
            op(43, &[ty, id, bits]);
        }
        if self.coop {
            let c = |n: u32| constants[&(UINT, n)];
            op(4456, &[COOP_A, HALF, c(3), c(16), c(16), c(0)]);
            op(4456, &[COOP_B, HALF, c(3), c(16), c(16), c(1)]);
            op(4456, &[COOP_C, FLOAT, c(3), c(16), c(16), c(2)]);
            op(46, &[COOP_C, COOP_ZERO]); // OpConstantNull
        }
        op(59, &[INPUT_VEC, GROUP, 1]);
        op(59, &[INPUT_UINT, LANE, 1]);
        for id in BUFFERS {
            op(59, &[STORAGE_PTR, id, storage_class]);
        }
        op(59, &[PUSH_PTR, PARAMETERS, 9]);
        op(59, &[SCRATCH_PTR, SHARED, 4]);
        if self.coop {
            op(59, &[SCRATCH_HALF_PTR, SHARED_HALF, 4]);
        }
        words.extend(self.body.into_inner());
        words
    }

    fn id(&self) -> u32 {
        let id = self.next.get();
        self.next.set(id + 1);
        id
    }

    fn emit(&self, op: u32, args: &[u32]) {
        instruction(&mut self.body.borrow_mut(), op, args)
    }

    fn label(&self, id: u32) {
        self.emit(248, &[id]);
        self.block.set(id);
    }

    fn value(&self, op: u32, ty: u32, args: &[u32]) -> u32 {
        let id = self.id();
        let mut body = self.body.borrow_mut();
        body.extend([((3 + args.len() as u32) << 16) | op, ty, id]);
        body.extend_from_slice(args);
        id
    }

    fn constant(&self, ty: u32, bits: u32) -> u32 {
        *self.constants.borrow_mut().entry((ty, bits)).or_insert_with(|| self.id())
    }

    pub fn u(&self, n: u32) -> Index<'_> {
        Index(self, self.constant(UINT, n))
    }

    pub fn f(&self, x: f32) -> Float<'_> {
        Float(self, self.constant(FLOAT, x.to_bits()))
    }

    pub fn param(&self, n: u32) -> Index<'_> {
        assert!(n < PARAMS as u32);
        let at = self.value(65, PARAM_PTR, &[PARAMETERS, self.u(n).1]); // OpAccessChain
        Index(self, self.value(61, UINT, &[at]))
    }

    pub fn group(&self) -> Index<'_> {
        let xyz = self.value(61, VEC3U, &[GROUP]);
        Index(self, self.value(81, UINT, &[xyz, 0])) + self.param(0)
    }

    pub fn lane(&self) -> Index<'_> {
        Index(self, self.value(61, UINT, &[LANE]))
    }

    fn address(&self, binding: usize, i: Index) -> u32 {
        self.value(65, WORD_PTR, &[BUFFERS[binding], self.u(0).1, i.1])
    }

    /// From here on, binding 1 is the buffer at an address, given as its low and high word. Nothing checks reads from it. Only
    /// for modules with `shuffle`, and within the block that this is called in.
    pub fn reach(&self, low: Index, high: Index) {
        assert!(self.shuffle && !self.coop);
        let address = self.value(80, VEC2U, &[low.1, high.1]); // OpCompositeConstruct
        self.far.set(Some(self.value(124, FAR_PTR, &[address]))); // OpBitcast
    }

    pub fn word(&self, binding: usize, i: Index) -> Index<'_> {
        if let (1, Some(far)) = (binding, self.far.get()) {
            let at = self.value(65, FAR_WORD_PTR, &[far, self.u(0).1, i.1]);
            return Index(self, self.value(61, UINT, &[at, 2, 4])); // Aligned to 4 bytes
        }
        Index(self, self.value(61, UINT, &[self.address(binding, i)]))
    }

    pub fn load(&self, binding: usize, i: Index) -> Float<'_> {
        self.word(binding, i).as_float()
    }

    pub fn store(&self, i: Index, x: Float) {
        self.store_at(0, i, x);
    }
    pub fn store_at(&self, binding: usize, i: Index, x: Float) {
        self.store_word(binding, i, x.bits());
    }
    pub fn store_word(&self, binding: usize, i: Index, x: Index) {
        self.emit(62, &[self.address(binding, i), x.1]);
    }

    /// One if `end` is at most `limit`, or zero.
    pub fn whole<'a>(&'a self, end: Index<'a>, limit: Index<'a>) -> Index<'a> {
        limit.lt(end).index(self.u(0), self.u(1))
    }

    pub fn when_less(&self, i: Index, end: Index, f: impl FnOnce()) {
        let (yes, merge) = (self.id(), self.id());
        let test = self.value(176, BOOL, &[i.1, end.1]); // OpULessThan
        self.emit(247, &[merge, 0]); // OpSelectionMerge
        self.emit(250, &[test, yes, merge]);
        self.label(yes);
        f();
        self.emit(249, &[merge]);
        self.label(merge);
    }

    /// A guarded storage read. Clamping a spare lane onto another lane's
    /// address would race that lane's store in an in-place operation.
    pub fn guarded<'a>(&'a self, i: Index, end: Index, load: impl FnOnce() -> Float<'a>) -> Float<'a> {
        let entry = self.block.get();
        let mut read = (0, 0);
        self.when_less(i, end, || read = (load().1, self.block.get()));
        Float(self, self.value(245, FLOAT, &[self.f(0.).1, entry, read.0, read.1]))
    }

    /// Structured loop with N loop-carried floats. Nested loops and selections may change
    /// the current block, so every back edge goes through its own continue block.
    pub fn fold<'a, const N: usize>(
        &'a self, start: Index<'a>, end: Index<'a>, step: u32, init: [Float<'a>; N],
        f: impl FnOnce(Index<'a>, [Float<'a>; N]) -> [Float<'a>; N],
    ) -> [Float<'a>; N] {
        self.fold_by(start, end, self.u(step), init, f)
    }

    pub fn fold_by<'a, const N: usize>(
        &'a self, start: Index<'a>, end: Index<'a>, step: Index<'a>, init: [Float<'a>; N],
        f: impl FnOnce(Index<'a>, [Float<'a>; N]) -> [Float<'a>; N],
    ) -> [Float<'a>; N] {
        self.carry(start, end, step, FLOAT, init.map(|x| x.1), |i, acc| f(i, acc.map(|x| Float(self, x))).map(|x| x.1))
            .map(|x| Float(self, x))
    }

    /// The same with loop-carried integers.
    pub fn fold_words<'a, const N: usize>(
        &'a self, start: Index<'a>, end: Index<'a>, step: u32, init: [Index<'a>; N],
        f: impl FnOnce(Index<'a>, [Index<'a>; N]) -> [Index<'a>; N],
    ) -> [Index<'a>; N] {
        self.carry(start, end, self.u(step), UINT, init.map(|x| x.1), |i, acc| f(i, acc.map(|x| Index(self, x))).map(|x| x.1))
            .map(|x| Index(self, x))
    }

    fn carry<'a, const N: usize>(
        &'a self, start: Index<'a>, end: Index<'a>, step: Index<'a>, ty: u32, init: [u32; N],
        f: impl FnOnce(Index<'a>, [u32; N]) -> [u32; N],
    ) -> [u32; N] {
        let entry = self.block.get();
        let (header, body, next, exit) = (self.id(), self.id(), self.id(), self.id());
        let after = self.id();
        let carried: [u32; N] = std::array::from_fn(|_| self.id());
        self.emit(249, &[header]);
        self.label(header);
        let i = Index(self, self.value(245, UINT, &[start.1, entry, after, next])); // OpPhi
        let acc = std::array::from_fn(|k| self.value(245, ty, &[init[k], entry, carried[k], next]));
        let test = self.value(176, BOOL, &[i.1, end.1]);
        self.emit(246, &[exit, next, 0]); // OpLoopMerge
        self.emit(250, &[test, body, exit]);
        self.label(body);
        let updated = f(i, acc);
        self.emit(249, &[next]);
        self.label(next);
        self.emit(128, &[UINT, after, i.1, step.1]); // OpIAdd
        for (dst, src) in carried.into_iter().zip(updated) {
            self.emit(83, &[ty, dst, src]); // OpCopyObject
        }
        self.emit(249, &[header]);
        self.label(exit);
        acc
    }

    pub fn barrier(&self) {
        let scope = self.u(2).1; // Workgroup
        let semantics = self.u(0x108).1; // AcquireRelease | WorkgroupMemory
        self.emit(224, &[scope, scope, semantics]);
    }
    fn scratch(&self, i: Index) -> u32 {
        self.value(65, ELEMENT_PTR, &[SHARED, i.1])
    }
    pub fn share(&self, i: Index, value: Float) {
        self.emit(62, &[self.scratch(i), value.1]);
    }
    pub fn shared(&self, i: Index) -> Float<'_> {
        Float(self, self.value(61, FLOAT, &[self.scratch(i)]))
    }

    pub fn coop_zero(&self) -> Coop<'_> {
        assert!(self.coop);
        Coop(std::marker::PhantomData, COOP_ZERO)
    }
    /// Half floats of a storage buffer from word `at` on, whose rows (of A) or columns (of B) are `stride` words apart.
    pub fn coop_panel(&self, binding: usize, at: Index, stride: Index, b: bool) -> Coop<'_> {
        assert!(self.coop);
        let (ty, layout) = if b { (COOP_B, 1) } else { (COOP_A, 0) };
        let ptr = self.address(binding, at);
        Coop(std::marker::PhantomData, self.value(4457, ty, &[ptr, self.u(layout).1, stride.1, 0x20]))
    }
    /// Writes the columns of `c` to the output, `stride` words apart.
    pub fn coop_store_columns(&self, at: Index, c: Coop, stride: Index) {
        let ptr = self.address(0, at);
        self.emit(4458, &[ptr, c.1, self.u(1).1, stride.1, 0x20]);
    }
    pub fn coop_mma<'a>(&'a self, a: Coop<'a>, b: Coop<'a>, c: Coop<'a>) -> Coop<'a> {
        Coop(std::marker::PhantomData, self.value(4459, COOP_C, &[a.1, b.1, c.1]))
    }
    pub fn coop_store_c(&self, offset: Index, c: Coop, stride: Index) {
        let ptr = self.scratch(offset);
        self.emit(4458, &[ptr, c.1, self.u(0).1, stride.1, 0x20]);
    }
    pub fn fold_coop<'a, const N: usize>(
        &'a self, start: Index<'a>, end: Index<'a>, step: u32, init: [Coop<'a>; N],
        f: impl FnOnce(Index<'a>, [Coop<'a>; N]) -> [Coop<'a>; N],
    ) -> [Coop<'a>; N] {
        self.carry(start, end, self.u(step), COOP_C, init.map(|x| x.1), |i, acc| {
            f(i, acc.map(|x| Coop(std::marker::PhantomData, x))).map(|x| x.1)
        })
        .map(|x| Coop(std::marker::PhantomData, x))
    }

    /// Workgroup scratch avoids assuming the native subgroup size or shuffle support.
    /// The last barrier protects readers when the next token reuses the same scratch.
    pub fn reduce<'a, const N: usize>(
        &'a self, x: [Float<'a>; N],
        merge: impl Fn([Float<'a>; N], [Float<'a>; N]) -> [Float<'a>; N],
    ) -> [Float<'a>; N] {
        assert!(N <= 2);
        // A single native subgroup can exchange partials directly. Every
        // lane participates and receives the same reduction tree.
        if self.shuffle {
            let mut total = x;
            let mut step = LANES / 2;
            while step > 0 {
                let other = total.map(|v| Float(self, self.value(346, FLOAT, &[self.u(3).1, v.1, self.u(step).1])));
                total = merge(total, other);
                step /= 2;
            }
            return total;
        }
        let lane = self.lane();
        let write = |v: [Float; N]| {
            for (j, f) in v.into_iter().enumerate() {
                self.emit(62, &[self.scratch(lane + self.u(j as u32 * LANES)), f.1]);
            }
        };
        let read = |i| std::array::from_fn(|j| self.shared(i + self.u(j as u32 * LANES)));
        write(x);
        self.barrier();
        let mut stride = LANES / 2;
        while stride != 0 {
            self.when_less(lane, self.u(stride), || {
                write(merge(read(lane), read(lane + self.u(stride))));
            });
            self.barrier();
            stride /= 2;
        }
        let total = read(self.u(0));
        self.barrier();
        total
    }

    pub fn sum<'a>(&'a self, x: Float<'a>) -> Float<'a> {
        self.reduce([x], |[a], [b]| [a + b])[0]
    }

    pub fn shuffle_u32<'a>(&'a self, x: Index<'a>, id: Index<'a>) -> Index<'a> {
        assert!(self.shuffle);
        Index(self, self.value(345, UINT, &[self.u(3).1, x.1, id.1])) // OpGroupNonUniformShuffle
    }

    pub fn shuffle_xor_u32<'a>(&'a self, x: Index<'a>, mask: u32) -> Index<'a> {
        assert!(self.shuffle);
        Index(self, self.value(346, UINT, &[self.u(3).1, x.1, self.u(mask).1]))
    }

    /// Packed 4x8-bit signed integer dot product (`OpSDot`), returning a signed 32-bit sum bitcast to `Index`.
    pub fn sdot_i32<'a>(&'a self, a: Index<'a>, b: Index<'a>) -> Index<'a> {
        assert!(self.dot4);
        let sum = self.value(4450, INT, &[a.1, b.1, 0]);
        Index(self, self.value(124, UINT, &[sum]))
    }

    pub fn sdot<'a>(&'a self, a: Index<'a>, b: Index<'a>) -> Float<'a> {
        assert!(self.dot4);
        let sum = self.value(4450, INT, &[a.1, b.1, 0]);
        Float(self, self.value(111, FLOAT, &[sum]))
    }

    /// Exclusive prefix and the lane total. Keep reads and writes in separate
    /// phases, including when a workgroup spans several hardware subgroups.
    pub fn prefix<'a>(&'a self, x: Float<'a>) -> (Float<'a>, Float<'a>) {
        let lane = self.lane();
        let mut through = x;
        let mut d = 1;
        loop {
            self.emit(62, &[self.scratch(lane), through.1]);
            self.barrier();
            if d == LANES {
                let total = self.shared(self.u(LANES - 1));
                self.barrier();
                return (through - x, total);
            }
            let v = self.shared((lane - self.u(d)) & self.u(LANES - 1));
            self.barrier();
            through = through + lane.lt(self.u(d)).pick(self.f(0.), v);
            d *= 2;
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Test<'a>(&'a Module, u32);
impl<'a> Test<'a> {
    pub fn pick(self, yes: Float<'a>, no: Float<'a>) -> Float<'a> {
        Float(self.0, self.0.value(169, FLOAT, &[self.1, yes.1, no.1]))
    }
    pub fn index(self, yes: Index<'a>, no: Index<'a>) -> Index<'a> {
        Index(self.0, self.0.value(169, UINT, &[self.1, yes.1, no.1]))
    }
}
impl<'a> Index<'a> {
    /// The next multiple of `by`.
    pub fn round_up(self, by: u32) -> Self {
        let m = self.0;
        (self + m.u(by - 1)) / m.u(by) * m.u(by)
    }
    pub fn lt(self, rhs: Self) -> Test<'a> {
        Test(self.0, self.0.value(176, BOOL, &[self.1, rhs.1]))
    }
    pub fn eq(self, rhs: Self) -> Test<'a> {
        Test(self.0, self.0.value(170, BOOL, &[self.1, rhs.1]))
    }
    pub fn min(self, other: Self) -> Self {
        Self(self.0, self.0.value(12, UINT, &[GLSL, 38, self.1, other.1])) // UMin
    }
    pub fn float(self) -> Float<'a> {
        Float(self.0, self.0.value(112, FLOAT, &[self.1])) // OpConvertUToF
    }
    pub fn signed_float(self) -> Float<'a> {
        let s = self.0.value(124, INT, &[self.1]);
        Float(self.0, self.0.value(111, FLOAT, &[s])) // OpConvertSToF
    }
    pub fn as_float(self) -> Float<'a> {
        Float(self.0, self.0.value(124, FLOAT, &[self.1])) // OpBitcast
    }
    pub fn module(self) -> &'a Module { self.0 }
    pub fn low_half(self) -> Float<'a> {
        self.unpack_halves().0
    }
    pub fn unpack_halves(self) -> (Float<'a>, Float<'a>) {
        let pair = self.0.value(12, VEC2F, &[GLSL, 62, self.1]); // UnpackHalf2x16
        (
            Float(self.0, self.0.value(81, FLOAT, &[pair, 0])),
            Float(self.0, self.0.value(81, FLOAT, &[pair, 1])),
        )
    }
    /// One if an odd number of bits is set.
    pub fn parity(self) -> Self {
        Self(self.0, self.0.value(205, UINT, &[self.1])) & self.0.u(1) // OpBitCount
    }
}

macro_rules! binary {
    ($ty:ident, $kind:ident, $($trait:ident $method:ident $opcode:literal),+) => {$(
        impl ops::$trait for $ty<'_> {
            type Output = Self;
            fn $method(self, rhs: Self) -> Self {
                Self(self.0, self.0.value($opcode, $kind, &[self.1, rhs.1]))
            }
        }
    )+};
}
binary!(Index, UINT, Add add 128, Sub sub 130, Mul mul 132, Div div 134, Rem rem 137,
    Shl shl 196, Shr shr 194, BitOr bitor 197, BitXor bitxor 198, BitAnd bitand 199);
binary!(Float, FLOAT, Add add 129, Sub sub 131, Mul mul 133, Div div 136);

impl ops::Neg for Float<'_> {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0, self.0.value(127, FLOAT, &[self.1]))
    }
}
binary!(Test, BOOL, BitAnd bitand 167, BitOr bitor 166);
impl<'a> Float<'a> {
    pub fn bits(self) -> Index<'a> {
        Index(self.0, self.0.value(124, UINT, &[self.1]))
    }
    pub fn uint(self) -> Index<'a> {
        Index(self.0, self.0.value(109, UINT, &[self.1]))
    }
    pub fn eq(self, rhs: Self) -> Test<'a> {
        Test(self.0, self.0.value(180, BOOL, &[self.1, rhs.1]))
    }
    pub fn gt(self, rhs: Self) -> Test<'a> {
        Test(self.0, self.0.value(186, BOOL, &[self.1, rhs.1]))
    }
    /// Two half floats in a word, this one in its low half.
    pub fn halves(self, high: Self) -> Index<'a> {
        let pair = self.0.value(80, VEC2F, &[self.1, high.1]); // OpCompositeConstruct
        Index(self.0, self.0.value(12, UINT, &[GLSL, 58, pair])) // PackHalf2x16
    }
    pub fn abs(self) -> Self { self.glsl(4) }
    pub fn floor(self) -> Self { self.glsl(8) }
    pub fn tanh(self) -> Self { self.glsl(21) }
    pub fn sqrt(self) -> Self { self.glsl(31) }
    pub fn ln(self) -> Self { self.glsl(28) }
    fn glsl(self, op: u32) -> Self {
        Self(self.0, self.0.value(12, FLOAT, &[GLSL, op, self.1]))
    }
}
impl Real for Float<'_> {
    fn number(self, value: f32) -> Self {
        self.0.f(value)
    }
    fn exp2(self) -> Self {
        self.glsl(29)
    }
    fn log2(self) -> Self { self.glsl(30) }
    fn rsqrt(self) -> Self {
        self.glsl(32)
    }
    fn cos_sin(self) -> (Self, Self) {
        (self.glsl(14), self.glsl(13))
    }
    fn greater(self, other: Self, yes: Self, no: Self) -> Self {
        self.gt(other).pick(yes, no)
    }
}

impl<'a> super::portable::Device for &'a Module {
    type I = Index<'a>;
    type F = Float<'a>;

    fn index(self, n: usize) -> Self::I { self.u(n as u32) }
    fn float(self, i: Self::I) -> Self::F { i.float() }
    fn number(self, x: f32) -> Self::F { self.f(x) }
    fn lane(self) -> Self::I { Module::lane(self) }
    fn group(self) -> Self::I { Module::group(self) }
    fn sum(self, x: Self::F) -> Self::F { Module::sum(self, x) }
    fn stripes(self, width: Self::I, chunks: usize, load: bool, mut f: impl FnMut(usize, Self::I)) {
        for j in 0..chunks {
            let i = self.lane() + self.u(j as u32 * LANES);
            if j + 1 < chunks {
                f(j, i);
            } else if load {
                f(j, i.min(width - self.u(1)));
            } else {
                self.when_less(i, width, || f(j, i));
            }
        }
    }
    fn when_less(self, i: Self::I, n: Self::I, f: impl FnOnce()) {
        Module::when_less(self, i, n, f);
    }
    fn read_or_zero(self, i: Self::I, end: Self::I, read: impl FnOnce() -> Self::F) -> Self::F {
        self.guarded(i, end, read)
    }
    fn fold_by<const N: usize>(
        self, first: Self::I, end: Self::I, step: Self::I, init: [Self::F; N],
        f: impl FnMut(Self::I, [Self::F; N]) -> [Self::F; N],
    ) -> [Self::F; N] {
        Module::fold_by(self, first, end, step, init, f)
    }
}

impl<'a> super::blocks::Bits for Index<'a> {
    type F = Float<'a>;
    fn constant(self, n: usize) -> Self { self.0.u(n as u32) }
    fn right(self, shift: Self) -> Self { self >> shift }
    fn left(self, shift: Self) -> Self { self << shift }
    fn unsigned(self) -> Self::F { self.float() }
    fn signed_byte(self) -> Self::F {
        (self ^ self.0.u(128)).float() - self.0.f(128.)
    }
    fn less(self, end: Self, yes: Self, no: Self) -> Self {
        self.lt(end).index(yes, no)
    }
}

impl ops::Shr<usize> for Index<'_> {
    type Output = Self;
    fn shr(self, shift: usize) -> Self {
        self >> self.0.u(shift as u32)
    }
}

impl<'a> super::selection::Rank for &'a Module {
    type Test = Test<'a>;
    fn eq(self, a: Self::I, b: Self::I) -> Self::Test { a.eq(b) }
    fn same(self, a: Self::F, b: Self::F) -> Self::Test { a.eq(b) }
    fn gt(self, a: Self::F, b: Self::F) -> Self::Test { a.gt(b) }
    fn pick(self, test: Self::Test, yes: Self::F, no: Self::F) -> Self::F { test.pick(yes, no) }
    fn winner(self, pair: [Self::F; 2], _: bool) -> [Self::F; 2] {
        self.reduce(pair, |a, b| super::selection::best(self, a, b))
    }
}

impl<'a> super::nucleus::Search for &'a Module {
    fn lt(self, a: Self::I, b: Self::I) -> Self::Test { a.lt(b) }
    fn choose(self, test: Self::Test, yes: Self::I, no: Self::I) -> Self::I { test.index(yes, no) }
    fn ordered(self, score: Self::F) -> Self::I {
        let sign = self.u(1 << 31);
        let bits = score.bits();
        score.eq(self.f(0.)).index(sign, bits.lt(sign).index(bits ^ sign, bits ^ self.u(u32::MAX)))
    }
    fn digit(self, cut: Self::I, value: Self::I, shift: Self::I) -> Self::I {
        cut | (value << shift)
    }
    fn bits(self, value: Self::F) -> Self::I { value.bits() }
    fn from_bits(self, value: Self::I) -> Self::F { value.as_float() }
    fn peak(self, value: Self::F) -> Self::F {
        self.reduce([value], |[a], [b]| [b.greater(a, b, a)])[0]
    }
    fn prefix(self, value: Self::F) -> (Self::F, Self::F) { Module::prefix(self, value) }
}
