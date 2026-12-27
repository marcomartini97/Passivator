//! Kernels for instructions the build may lack: what the CPU has, and the one way into such a kernel.

/// Whether the CPU has these features. A build that already asks for them answers at compile time.
macro_rules! has {
    ($($(#[$m:meta])* $name:ident: [$($f:tt)+];)*) => { $(
        $(#[$m])*
        #[inline]
        pub fn $name() -> bool {
            #[cfg(test)]
            if !limit::allows(stringify!($name)) {
                return false;
            }
            $(std::arch::is_x86_feature_detected!($f))&&+
        }
    )* };
}
has! {
    /// AVX2 with fused multiply-adds.
    fma: ["avx2" "fma"];
    /// `fma` with VNNI on 256-bit vectors, for CPUs without AVX-512.
    avx_vnni: ["avx2" "fma" "avxvnni"];
    /// `fma` with half floats.
    fma_f16c: ["avx2" "fma" "f16c"];
    /// The first AVX-512 instructions.
    avx512: ["avx512f"];
    /// `avx512` on bytes and words, with half floats.
    avx512_f16c: ["avx512f" "avx512bw" "f16c"];
    /// `avx512_f16c` and VNNI.
    vnni_f16c: ["avx512f" "avx512bw" "avx512vnni" "f16c"];
    /// VNNI and the funnel shifts of VBMI2.
    vbmi2: ["avx512f" "avx512bw" "avx512vnni" "avx512vbmi2"];
    /// AVX-512 with VNNI, also on 256-bit vectors.
    vnni: ["avx512f" "avx512bw" "avx512vl" "avx512vnni"];
    /// `vnni` and the bit deposits of BMI2.
    vnni_bmi2: ["avx512f" "avx512bw" "avx512vl" "avx512vnni" "bmi2"];
    /// `vnni` and byte permutes across a vector.
    vbmi: ["avx512f" "avx512bw" "avx512vl" "avx512vnni" "avx512vbmi"];
}

/// Tests of the kernels for CPUs with less than this one.
#[cfg(test)]
pub(crate) mod limit {
    use std::cell::Cell;

    /// Levels by what they need: nothing, AVX2, VNNI on 256-bit vectors, everything the CPU has.
    #[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
    pub enum Limit {
        Portable,
        Avx2,
        AvxVnni,
        All,
    }
    pub const ALL: [Limit; 4] = [Limit::Portable, Limit::Avx2, Limit::AvxVnni, Limit::All];

    thread_local! { static LIMIT: Cell<Limit> = const { Cell::new(Limit::All) }; }

    pub(super) fn allows(level: &str) -> bool {
        let needs = match level {
            "fma" | "fma_f16c" => Limit::Avx2,
            "avx_vnni" => Limit::AvxVnni,
            _ => Limit::All,
        };
        needs <= LIMIT.get()
    }
    /// Runs `f` as on a CPU with no more than `limit`. Of this thread only: the workers of `parallel` keep all.
    pub fn with<T>(limit: Limit, f: impl FnOnce() -> T) -> T {
        struct Back(Limit);
        impl Drop for Back {
            fn drop(&mut self) {
                LIMIT.set(self.0);
            }
        }
        let _back = Back(LIMIT.replace(limit));
        f()
    }
}

/// Defines functions compiled for a level above (`on_cpu! { vnni => fn … }`). Their bodies may call safe
/// `#[target_feature]` functions of that level. Each call checks the CPU first, so the functions are safe.
macro_rules! on_cpu {
    ($level:ident => $($(#[$m:meta])* $v:vis fn $n:ident $(<$(const $c:ident: $ct:ty),+>)? ($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? { $($b:tt)* })+) => { $(
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        $v fn $n $(<$(const $c: $ct),+>)? ($($a: $t),*) $(-> $r)? {
            $crate::sys::cpu::on_cpu! { @$level fn kernel $(<$(const $c: $ct),+>)? ($($a: $t),*) $(-> $r)? { $($b)* } }
            assert!($crate::sys::cpu::$level(), "the CPU lacks {}", stringify!($level));
            // SAFETY: `kernel` is a safe function but for its CPU features, which were just checked.
            #[allow(unsafe_code)]
            unsafe { kernel $(::<$($c),+>)? ($($a),*) }
        }
    )+ };
    (@fma $($f:tt)*) => { #[target_feature(enable = "avx2,fma")] #[allow(clippy::too_many_arguments)] $($f)* };
    (@avx_vnni $($f:tt)*) => { #[target_feature(enable = "avx2,fma,avxvnni")] #[allow(clippy::too_many_arguments)] $($f)* };
    (@fma_f16c $($f:tt)*) => { #[target_feature(enable = "avx2,fma,f16c")] #[allow(clippy::too_many_arguments)] $($f)* };
    (@avx512 $($f:tt)*) => { #[target_feature(enable = "avx512f")] #[allow(clippy::too_many_arguments)] $($f)* };
    (@avx512_f16c $($f:tt)*) => { #[target_feature(enable = "avx512f,avx512bw,f16c")] #[allow(clippy::too_many_arguments)] $($f)* };
    (@vnni_f16c $($f:tt)*) => { #[target_feature(enable = "avx512f,avx512bw,avx512vnni,f16c")] #[allow(clippy::too_many_arguments)] $($f)* };
    (@vbmi2 $($f:tt)*) => { #[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512vbmi2")] #[allow(clippy::too_many_arguments)] $($f)* };
    (@vnni $($f:tt)*) => { #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")] #[allow(clippy::too_many_arguments)] $($f)* };
    (@vnni_bmi2 $($f:tt)*) => { #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,bmi2")] #[allow(clippy::too_many_arguments)] $($f)* };
    (@vbmi $($f:tt)*) => { #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")] #[allow(clippy::too_many_arguments)] $($f)* };
}
pub(crate) use on_cpu;
