//! Shared cold field-bound validation helpers for `*Constants` structs.
//!
//! Marked `#[inline(never)]` so all `<*Constants>::validate` methods across the workspace
//! share a single error-formatting path instead of emitting per-field inline `format!` code.

use crate::error::{FullposError, Result};

/// Scalar `f64` bound constraint checked by [`validate_fields`] and [`validate_array_fields`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldBound {
    /// Finite and strictly positive (`val.is_finite() && val > 0.0`).
    Positive,
    /// Finite and non-negative (`val.is_finite() && val >= 0.0`).
    NonNegative,
    /// Finite and within the closed unit interval `[0.0, 1.0]`.
    UnitInterval,
    /// Finite (`val.is_finite()`).
    Finite,
}

impl FieldBound {
    #[inline]
    fn matches(self, val: f64) -> bool {
        match self {
            Self::Positive => val.is_finite() && val > 0.0,
            Self::NonNegative => val.is_finite() && val >= 0.0,
            Self::UnitInterval => val.is_finite() && (0.0..=1.0).contains(&val),
            Self::Finite => val.is_finite(),
        }
    }

    #[inline]
    fn description(self) -> &'static str {
        match self {
            Self::Positive => "finite and positive",
            Self::NonNegative => "finite and non-negative",
            Self::UnitInterval => "finite and in [0, 1]",
            Self::Finite => "finite",
        }
    }
}

/// Validate a static slice of `(field_name, bound)` descriptors against runtime `f64` values.
///
/// Callers pass a `const` descriptor slice (stored in `.rodata`) and a packed slice of field
/// values (`&[self.f1, ...]`), avoiding per-field `format!` expansions in `.text`.
#[inline(never)]
pub fn validate_fields(
    type_name: &str,
    fields: &[(&'static str, FieldBound)],
    values: &[f64],
) -> Result<()> {
    for (&(field, bound), &val) in fields.iter().zip(values.iter()) {
        if !bound.matches(val) {
            return Err(FullposError::InvalidArgument(format!(
                "{type_name}.{field} must be {}, got {val}",
                bound.description()
            )));
        }
    }
    Ok(())
}

/// Validate a slice of fixed-size `f64` array fields against per-element [`FieldBound`] rules.
#[inline(never)]
pub fn validate_array_fields(
    type_name: &str,
    arrays: &[(&'static str, &[f64], FieldBound)],
) -> Result<()> {
    for &(field, elems, bound) in arrays {
        for (i, &val) in elems.iter().enumerate() {
            if !bound.matches(val) {
                return Err(FullposError::InvalidArgument(format!(
                    "{type_name}.{field}[{i}] must be {}, got {val}",
                    bound.description()
                )));
            }
        }
    }
    Ok(())
}

/// Validate scalar `f64` fields of a `*Constants` struct using a `.rodata` descriptor table.
#[macro_export]
macro_rules! validate_const_fields {
    ($self:expr, $type_name:expr, $( $bound:ident : [ $($field:ident),+ $(,)? ] ),+ $(,)?) => {{
        const _FIELDS: &[(&str, $crate::validate::FieldBound)] = &[
            $( $( (stringify!($field), $crate::validate::FieldBound::$bound), )+ )+
        ];
        $crate::validate::validate_fields(
            $type_name,
            _FIELDS,
            &[ $( $( $self.$field, )+ )+ ],
        )
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_fields_accepts_valid_and_rejects_invalid_bounds() {
        const FIELDS: &[(&str, FieldBound)] = &[
            ("pos", FieldBound::Positive),
            ("nonneg", FieldBound::NonNegative),
            ("unit", FieldBound::UnitInterval),
            ("fin", FieldBound::Finite),
        ];

        assert!(validate_fields("Demo", FIELDS, &[1.0, 0.0, 0.5, -42.0]).is_ok());
        assert!(validate_fields("Demo", FIELDS, &[1.0, 0.0, 0.0, 0.0]).is_ok());
        assert!(validate_fields("Demo", FIELDS, &[1.0, 0.0, 1.0, 0.0]).is_ok());

        let err_pos = validate_fields("Demo", FIELDS, &[0.0, 0.0, 0.5, 0.0]).unwrap_err();
        assert!(err_pos.to_string().contains("Demo.pos"));
        assert!(err_pos.to_string().contains("finite and positive"));

        let err_nn = validate_fields("Demo", FIELDS, &[1.0, -0.1, 0.5, 0.0]).unwrap_err();
        assert!(err_nn.to_string().contains("Demo.nonneg"));
        assert!(err_nn.to_string().contains("finite and non-negative"));

        let err_unit = validate_fields("Demo", FIELDS, &[1.0, 0.0, 1.1, 0.0]).unwrap_err();
        assert!(err_unit.to_string().contains("Demo.unit"));
        assert!(err_unit.to_string().contains("finite and in [0, 1]"));

        let err_fin = validate_fields("Demo", FIELDS, &[1.0, 0.0, 0.5, f64::NAN]).unwrap_err();
        assert!(err_fin.to_string().contains("Demo.fin"));
        assert!(err_fin.to_string().contains("finite"));
    }

    #[test]
    fn validate_array_fields_checks_element_indices() {
        let ok_arr = [0.0, 1.0, -2.5];
        assert!(validate_array_fields("Demo", &[("poly", &ok_arr, FieldBound::Finite)]).is_ok());

        let bad_arr = [1.0, f64::INFINITY, 2.0];
        let err =
            validate_array_fields("Demo", &[("poly", &bad_arr, FieldBound::Finite)]).unwrap_err();
        assert!(err.to_string().contains("Demo.poly[1]"));
    }
}
