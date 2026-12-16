//! Frame-axis sequential and parallel batch execution helpers.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Validate that all batch slices share length and every input frame passes `validate_frame`
/// before any dispatch or output mutation occurs.
#[track_caller]
pub(crate) fn validate_batch_slices<I, W, O, R>(
    operation: &'static str,
    inputs: &[I],
    workspaces: &[W],
    outputs: &[O],
    results: &[R],
    mut validate_frame: impl FnMut(usize, &I),
) {
    let count = inputs.len();
    assert_eq!(
        workspaces.len(),
        count,
        "{operation}: workspaces length {} does not match inputs length {count}",
        workspaces.len()
    );
    assert_eq!(
        outputs.len(),
        count,
        "{operation}: outputs length {} does not match inputs length {count}",
        outputs.len()
    );
    assert_eq!(
        results.len(),
        count,
        "{operation}: results length {} does not match inputs length {count}",
        results.len()
    );
    for (index, input) in inputs.iter().enumerate() {
        validate_frame(index, input);
    }
}

/// Execute `decode` sequentially across pre-validated slices.
pub(crate) fn run_batch_seq<I, W, O, R>(
    inputs: &[I],
    workspaces: &mut [W],
    outputs: &mut [O],
    results: &mut [R],
    decode: impl Fn(&I, &mut W, &mut O) -> R,
) {
    for (((input, workspace), output), slot) in inputs
        .iter()
        .zip(workspaces.iter_mut())
        .zip(outputs.iter_mut())
        .zip(results.iter_mut())
    {
        *slot = decode(input, workspace, output);
    }
}

/// Execute `decode` in parallel across pre-validated slices via `rayon`.
#[cfg(feature = "parallel")]
pub(crate) fn run_batch_par<I, W, O, R>(
    inputs: &[I],
    workspaces: &mut [W],
    outputs: &mut [O],
    results: &mut [R],
    decode: impl Fn(&I, &mut W, &mut O) -> R + Sync,
) where
    I: Sync,
    W: Send,
    O: Send,
    R: Send,
{
    inputs
        .par_iter()
        .zip(workspaces.par_iter_mut())
        .zip(outputs.par_iter_mut())
        .zip(results.par_iter_mut())
        .for_each(|(((input, workspace), output), slot)| {
            *slot = decode(input, workspace, output);
        });
}
