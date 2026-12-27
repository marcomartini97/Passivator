//! Borrows the compiler cannot follow: a value next to what borrows it, and a thread that borrows from the one that started it.
use std::{marker::PhantomData, mem::ManuallyDrop, ptr::NonNull, thread::JoinHandle};

/// An `O` and a `U` made from a borrow of it. The `U` is dropped first.
pub struct Owned<'a, O, U> {
    user: ManuallyDrop<U>,
    owner: NonNull<O>,
    _own: PhantomData<(Box<O>, &'a O)>,
}

// SAFETY: it hands out `&O` and `&U`, as a pair of the two would, and drops both on one thread.
unsafe impl<O: Send + Sync, U: Send> Send for Owned<'_, O, U> {}
unsafe impl<O: Send + Sync, U: Sync> Sync for Owned<'_, O, U> {}

impl<'a, O, U> Owned<'a, O, U> {
    /// # Safety
    /// The borrow `make` gets ends with this value, not with 'a: nothing outside the `U` may keep it, and nobody may take
    /// it out of the `U` for longer than they hold this.
    pub unsafe fn new<E>(owner: O, make: impl FnOnce(&'a O) -> Result<U, E>) -> Result<Self, E> {
        struct Free<O>(NonNull<O>);
        impl<O> Drop for Free<O> {
            // SAFETY: from `Box::leak` below, and freed once.
            fn drop(&mut self) {
                drop(unsafe { Box::from_raw(self.0.as_ptr()) });
            }
        }
        let guard = Free(NonNull::from(Box::leak(Box::new(owner))));
        // SAFETY: it stays in place until `drop`; the caller sees to the rest. `guard` frees it when `make` fails.
        let user = make(unsafe { &*guard.0.as_ptr() })?;
        Ok(Owned {
            user: ManuallyDrop::new(user),
            owner: ManuallyDrop::new(guard).0,
            _own: PhantomData,
        })
    }
    // SAFETY: alive until `drop`, and never borrowed mutably.
    pub fn owner(&self) -> &O {
        unsafe { self.owner.as_ref() }
    }
}
impl<O, U> std::ops::Deref for Owned<'_, O, U> {
    type Target = U;
    fn deref(&self) -> &U {
        &self.user
    }
}
impl<O, U> Drop for Owned<'_, O, U> {
    fn drop(&mut self) {
        // SAFETY: neither is used again, and the borrower goes before what it borrows.
        unsafe {
            ManuallyDrop::drop(&mut self.user);
            drop(Box::from_raw(self.owner.as_ptr()));
        }
    }
}

/// A thread that borrows for 'a. Dropping this waits for it to end.
pub struct Joined<'a>(Option<JoinHandle<()>>, PhantomData<&'a ()>);

impl<'a> Joined<'a> {
    /// # Safety
    /// The value is dropped, never leaked (`mem::forget`): that is what ends the thread before 'a does.
    pub unsafe fn spawn(name: &str, f: impl FnOnce() + Send + 'a) -> std::io::Result<Self> {
        let f: Box<dyn FnOnce() + Send + 'a> = Box::new(f);
        // SAFETY: only the lifetime changes, and the thread is joined within it.
        let f: Box<dyn FnOnce() + Send + 'static> = unsafe { std::mem::transmute(f) };
        Ok(Joined(
            Some(std::thread::Builder::new().name(name.into()).spawn(f)?),
            PhantomData,
        ))
    }
}
impl Joined<'_> {
    pub fn is_finished(&self) -> bool {
        self.0.as_ref().is_none_or(|t| t.is_finished())
    }
}
impl Drop for Joined<'_> {
    fn drop(&mut self) {
        if let Some(t) = self.0.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct Log<'l>(&'l Mutex<Vec<&'static str>>, &'static str);
    impl Drop for Log<'_> {
        fn drop(&mut self) {
            self.0.lock().unwrap().push(self.1);
        }
    }

    #[test]
    fn the_borrower_goes_first() {
        let log = Mutex::new(vec![]);
        // SAFETY: the borrow stays inside.
        let ok = unsafe { Owned::new(Log(&log, "owner"), |o| Ok::<_, ()>((Log(o.0, "user"), o))) }
            .ok()
            .unwrap();
        assert_eq!((ok.0.1, ok.1.1, ok.owner().1), ("user", "owner", "owner"));
        drop(ok);
        assert_eq!(*log.lock().unwrap(), ["user", "owner"]);
        // SAFETY: as above.
        assert!(unsafe { Owned::<_, ()>::new(Log(&log, "failed"), |_| Err(())) }.is_err());
        assert_eq!(log.lock().unwrap().len(), 3);
    }

    #[test]
    fn dropping_waits_for_the_thread() {
        let mut n = 0;
        // SAFETY: dropped on the next line.
        drop(
            unsafe {
                Joined::spawn("passivator-test", || {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    n = 7;
                })
            }
            .unwrap(),
        );
        assert_eq!(n, 7);
    }
}
