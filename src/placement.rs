//! Keep the Gekko dispatch thread off sibling logical processors while a
//! field runs. Never change host process affinity or serialized state.
use windows_sys::Win32::System::{SystemInformation::*, Threading::*};

fn candidate(mut cores: Vec<usize>) -> usize {
    // Hybrid or small systems are better left to the host scheduler.
    if cores.len() < 6 || cores.iter().any(|m| m.count_ones() != 2) {
        return 0;
    }
    cores.sort_unstable_by_key(|m| m.trailing_zeros());
    // Leave the first cores to the host, audio, graphics and system work.
    let start = cores.len().div_ceil(3);
    cores[start..]
        .iter()
        .fold(0, |mask, &m| mask | m.isolate_lowest_one())
}
pub(crate) fn detect() -> usize {
    if std::env::var_os("GCX_SYSTEM_SCHEDULER").is_some() {
        return 0;
    }
    // SAFETY: query required bytes first and pass an aligned array of
    // complete records. A topology change can fail the second call.
    unsafe {
        if GetActiveProcessorGroupCount() != 1 {
            return 0;
        }
        let mut bytes = 0;
        GetLogicalProcessorInformation(std::ptr::null_mut(), &mut bytes);
        let unit = size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
        if bytes == 0 || bytes > 1024 * 1024 || !(bytes as usize).is_multiple_of(unit) {
            return 0;
        }
        let mut data = vec![SYSTEM_LOGICAL_PROCESSOR_INFORMATION::default(); bytes as usize / unit];
        if GetLogicalProcessorInformation(data.as_mut_ptr(), &mut bytes) == 0 {
            return 0;
        }
        candidate(
            data.iter()
                .take(bytes as usize / unit)
                .filter(|r| r.Relationship == RelationProcessorCore)
                .map(|r| r.ProcessorMask)
                .collect(),
        )
    }
}
/// Let a worker run beside a game without slowing it down. Pinning it to other
/// cores as well took time from the graphics driver.
#[cfg(feature = "host-gpu")]
pub(crate) fn stay_behind() {
    // SAFETY: affects the calling thread only.
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}
pub(crate) struct Guard(usize, std::marker::PhantomData<*mut ()>);
fn current() -> usize {
    // SAFETY: stack storage has the API's exact GROUP_AFFINITY layout.
    unsafe {
        let mut group = GROUP_AFFINITY::default();
        if GetThreadGroupAffinity(GetCurrentThread(), &mut group) == 0 {
            0
        } else {
            group.Mask
        }
    }
}
pub(crate) fn enter(preferred: usize) -> Option<Guard> {
    if preferred == 0 {
        return None;
    }
    let old = current();
    if preferred & old != preferred || old == preferred {
        return None;
    }
    // SAFETY: the requested mask is a nonempty subset of the calling
    // thread's current mask. A failed operation leaves it unchanged.
    let mask = unsafe { SetThreadAffinityMask(GetCurrentThread(), preferred) };
    (mask != 0).then_some(Guard(mask, std::marker::PhantomData))
}
impl Drop for Guard {
    fn drop(&mut self) {
        // SAFETY: the guard is !Send and the saved mask came from this thread.
        unsafe {
            SetThreadAffinityMask(GetCurrentThread(), self.0);
        }
    }
}
#[test]
fn respects_host_affinity() {
    assert_eq!(
        candidate(vec![3, 12, 48, 192, 768, 3072, 12288, 49152]),
        0x5540
    );
    assert_eq!(candidate(vec![3, 12, 48, 192, 768, 1024]), 0);
    let before = current();
    {
        let _guard = enter(detect());
        assert_eq!(current() & !before, 0);
    }
    assert_eq!(current(), before);
}
