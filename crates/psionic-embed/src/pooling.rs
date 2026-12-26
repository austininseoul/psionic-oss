//! CLS pooling and L2 normalization, as `fastembed` does for BGE.

use anyhow::{Result, ensure};

/// Take token 0 of each `[batch, tokens, dim]` row and L2-normalize it.
pub(crate) fn cls_pool(
    hidden: &[f32],
    shape: [usize; 3],
    batch: usize,
    dim: usize,
) -> Result<Vec<Vec<f32>>> {
    let [rows, tokens, width] = shape;
    ensure!(
        rows == batch
            && tokens > 0
            && width == dim
            && dim > 0
            && hidden.len() == rows * tokens * width,
        "unexpected model output shape {shape:?} ({} values), expected [{batch}, tokens, {dim}]",
        hidden.len()
    );
    hidden
        .chunks_exact(tokens * width)
        .map(|row| l2_normalize(&row[..width]))
        .collect()
}

fn l2_normalize(v: &[f32]) -> Result<Vec<f32>> {
    let norm = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    ensure!(norm.is_finite(), "model output is not finite");
    let denom = norm.max(1e-12);
    Ok(v.iter().map(|&x| (f64::from(x) / denom) as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn takes_the_first_token_of_each_row_and_normalizes() -> Result<()> {
        let hidden = [3.0, 4.0, 9.0, 9.0, 0.0, -2.0, 7.0, 7.0];
        let out = cls_pool(&hidden, [2, 2, 2], 2, 2)?;
        assert_eq!(out, vec![vec![0.6, 0.8], vec![0.0, -1.0]]);
        Ok(())
    }

    #[test]
    fn zero_vector_stays_zero() -> Result<()> {
        assert_eq!(l2_normalize(&[0.0, 0.0])?, vec![0.0, 0.0]);
        Ok(())
    }

    #[test]
    fn rejects_bad_shapes_and_values() {
        let hidden = [1.0; 8];
        assert!(cls_pool(&hidden, [2, 2, 2], 1, 2).is_err());
        assert!(cls_pool(&hidden, [2, 2, 2], 2, 4).is_err());
        assert!(cls_pool(&hidden, [2, 0, 2], 2, 2).is_err());
        assert!(cls_pool(&hidden[..6], [2, 2, 2], 2, 2).is_err());
        assert!(cls_pool(&[f32::NAN, 1.0], [1, 1, 2], 1, 2).is_err());
    }
}
