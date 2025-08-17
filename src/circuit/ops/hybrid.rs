use super::*;
use crate::{
    circuit::{layouts, utils},
    fieldutils::{IntegerRep, integer_rep_to_felt},
    graph::multiplier_to_scale,
    tensor::{self, DataFormat, Tensor, TensorType, ValTensor},
};
use halo2curves::ff::PrimeField;
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};
// import run args from model

#[allow(missing_docs)]
/// An enum representing the operations that consist of both lookups and arithmetic operations.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum HybridOp {
    Ln {
        scale: utils::F32,
        eps: f64,
    },
    Rsqrt {
        input_scale: utils::F32,
        output_scale: utils::F32,
        eps: f64,
    },
    Sqrt {
        scale: utils::F32,
    },
    RoundHalfToEven {
        scale: utils::F32,
        legs: usize,
    },
    Ceil {
        scale: utils::F32,
        legs: usize,
    },
    Floor {
        scale: utils::F32,
        legs: usize,
    },
    Round {
        scale: utils::F32,
        legs: usize,
    },
    Recip {
        input_scale: utils::F32,
        output_scale: utils::F32,
        eps: f64,
    },
    Div {
        denom: utils::F32,
    },
    ReduceMax {
        axes: Vec<usize>,
    },
    ReduceArgMax {
        dim: usize,
    },
    SumPool {
        padding: Vec<(usize, usize)>,
        stride: Vec<usize>,
        kernel_shape: Vec<usize>,
        normalized: bool,
        data_format: DataFormat,
    },
    MaxPool {
        padding: Vec<(usize, usize)>,
        stride: Vec<usize>,
        pool_dims: Vec<usize>,
        data_format: DataFormat,
    },
    ReduceMin {
        axes: Vec<usize>,
    },
    ReduceArgMin {
        dim: usize,
    },
    Max,
    Min,
    Softmax {
        input_scale: utils::F32,
        output_scale: utils::F32,
        axes: Vec<usize>,
        eps: f64,
    },
    Output {
        decomp: bool,
    },
    Greater,
    GreaterEqual,
    Less,
    LessEqual,
    Equals,
    Gather {
        dim: usize,
        constant_idx: Option<Tensor<usize>>,
    },
    TopK {
        dim: usize,
        k: usize,
        largest: bool,
    },
    OneHot {
        dim: usize,
        num_classes: usize,
    },
}

impl<F: PrimeField + TensorType + PartialOrd + std::hash::Hash> Op<F> for HybridOp {
    ///
    fn requires_homogenous_input_scales(&self) -> Vec<usize> {
        match self {
            HybridOp::Greater { .. }
            | HybridOp::Less { .. }
            | HybridOp::Equals { .. }
            | HybridOp::GreaterEqual { .. }
            | HybridOp::Max
            | HybridOp::Min
            | HybridOp::LessEqual { .. } => {
                vec![0, 1]
            }
            _ => vec![],
        }
    }

    /// Returns a reference to the Any trait.
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_string(&self) -> String {
        match self {
            HybridOp::Rsqrt {
                input_scale,
                output_scale,
                eps,
            } => format!(
                "RSQRT (input_scale={}, output_scale={}, eps={})",
                input_scale, output_scale, eps
            ),
            HybridOp::Sqrt { scale } => format!("SQRT(scale={})", scale),
            HybridOp::Ln { scale, eps } => format!("LN(scale={}, eps={})", scale, eps),
            HybridOp::RoundHalfToEven { scale, legs } => {
                format!("ROUND_HALF_TO_EVEN(scale={}, legs={})", scale, legs)
            }
            HybridOp::Ceil { scale, legs } => format!("CEIL(scale={}, legs={})", scale, legs),
            HybridOp::Floor { scale, legs } => format!("FLOOR(scale={}, legs={})", scale, legs),
            HybridOp::Round { scale, legs } => format!("ROUND(scale={}, legs={})", scale, legs),

            HybridOp::Max => "MAX".to_string(),
            HybridOp::Min => "MIN".to_string(),
            HybridOp::Recip {
                input_scale,
                output_scale,
                eps,
            } => format!(
                "RECIP (input_scale={}, output_scale={}, eps={})",
                input_scale, output_scale, eps
            ),
            HybridOp::Div { denom } => format!("DIV (denom={})", denom),
            HybridOp::SumPool {
                padding,
                stride,
                kernel_shape,
                normalized,
                data_format,
            } => format!(
                "SUMPOOL (padding={:?}, stride={:?}, kernel_shape={:?}, normalized={}, data_format={:?})",
                padding, stride, kernel_shape, normalized, data_format
            ),
            HybridOp::ReduceMax { axes } => format!("REDUCEMAX (axes={:?})", axes),
            HybridOp::ReduceArgMax { dim } => format!("REDUCEARGMAX (dim={})", dim),
            HybridOp::MaxPool {
                padding,
                stride,
                pool_dims,
                data_format,
            } => format!(
                "MaxPool (padding={:?}, stride={:?}, pool_dims={:?}, data_format={:?})",
                padding, stride, pool_dims, data_format
            ),
            HybridOp::ReduceMin { axes } => format!("REDUCEMIN (axes={:?})", axes),
            HybridOp::ReduceArgMin { dim } => format!("REDUCEARGMIN (dim={})", dim),
            HybridOp::Softmax {
                input_scale,
                output_scale,
                axes,
                eps,
            } => {
                format!(
                    "SOFTMAX (input_scale={}, output_scale={}, axes={:?}, eps={})",
                    input_scale, output_scale, axes, eps
                )
            }
            HybridOp::Output { decomp } => {
                format!("OUTPUT (decomp={})", decomp)
            }
            HybridOp::Greater => "GREATER".to_string(),
            HybridOp::GreaterEqual => "GREATEREQUAL".to_string(),
            HybridOp::Less => "LESS".to_string(),
            HybridOp::LessEqual => "LESSEQUAL".to_string(),
            HybridOp::Equals => "EQUALS".into(),
            HybridOp::Gather { dim, .. } => format!("GATHER (dim={})", dim),
            HybridOp::TopK { k, dim, largest } => {
                format!("TOPK (k={}, dim={}, largest={})", k, dim, largest)
            }
            HybridOp::OneHot { dim, num_classes } => {
                format!("ONEHOT (dim={}, num_classes={})", dim, num_classes)
            }
        }
    }

    fn layout(
        &self,
        config: &mut crate::circuit::BaseConfig<F>,
        region: &mut RegionCtx<F>,
        values: &[ValTensor<F>],
    ) -> Result<Option<ValTensor<F>>, CircuitError> {
        Ok(Some(match self {
            HybridOp::Rsqrt {
                input_scale,
                output_scale,
                eps,
            } => layouts::rsqrt(
                config,
                region,
                values[..].try_into()?,
                *input_scale,
                *output_scale,
                *eps,
            )?,
            HybridOp::Sqrt { scale } => {
                layouts::sqrt(config, region, values[..].try_into()?, *scale)?
            }
            HybridOp::Ln { scale, eps } => {
                layouts::ln(config, region, values[..].try_into()?, *scale, *eps)?
            }
            HybridOp::RoundHalfToEven { scale, legs } => {
                layouts::round_half_to_even(config, region, values[..].try_into()?, *scale, *legs)?
            }
            HybridOp::Ceil { scale, legs } => {
                layouts::ceil(config, region, values[..].try_into()?, *scale, *legs)?
            }
            HybridOp::Floor { scale, legs } => {
                layouts::floor(config, region, values[..].try_into()?, *scale, *legs)?
            }
            HybridOp::Round { scale, legs } => {
                layouts::round(config, region, values[..].try_into()?, *scale, *legs)?
            }
            HybridOp::Max => layouts::max_comp(config, region, values[..].try_into()?)?,
            HybridOp::Min => layouts::min_comp(config, region, values[..].try_into()?)?,
            HybridOp::SumPool {
                padding,
                stride,
                kernel_shape,
                normalized,
                data_format,
            } => layouts::sumpool(
                config,
                region,
                values[..].try_into()?,
                padding,
                stride,
                kernel_shape,
                *normalized,
                *data_format,
            )?,
            HybridOp::Recip {
                input_scale,
                output_scale,
                eps,
            } => layouts::recip(
                config,
                region,
                values[..].try_into()?,
                integer_rep_to_felt(input_scale.0 as IntegerRep),
                integer_rep_to_felt(output_scale.0 as IntegerRep),
                *eps,
            )?,
            HybridOp::Div { denom, .. } => {
                if denom.0.fract() == 0.0 {
                    layouts::div(
                        config,
                        region,
                        values[..].try_into()?,
                        integer_rep_to_felt(denom.0 as IntegerRep),
                    )?
                } else {
                    layouts::nonlinearity(
                        config,
                        region,
                        values.try_into()?,
                        &LookupOp::Div { denom: *denom },
                    )?
                }
            }
            HybridOp::Gather { dim, constant_idx } => {
                if let Some(idx) = constant_idx {
                    tensor::ops::gather(values[0].get_inner_tensor()?, idx, *dim)?.into()
                } else {
                    layouts::gather(config, region, values[..].try_into()?, *dim)?
                }
            }

            HybridOp::MaxPool {
                padding,
                stride,
                pool_dims,
                data_format,
            } => layouts::max_pool(
                config,
                region,
                values[..].try_into()?,
                padding,
                stride,
                pool_dims,
                *data_format,
            )?,
            HybridOp::ReduceMax { axes } => {
                layouts::max_axes(config, region, values[..].try_into()?, axes)?
            }
            HybridOp::ReduceArgMax { dim } => {
                layouts::argmax_axes(config, region, values[..].try_into()?, *dim)?
            }
            HybridOp::ReduceMin { axes } => {
                layouts::min_axes(config, region, values[..].try_into()?, axes)?
            }
            HybridOp::ReduceArgMin { dim } => {
                layouts::argmin_axes(config, region, values[..].try_into()?, *dim)?
            }
            HybridOp::Softmax {
                input_scale,
                output_scale,
                axes,
                eps,
            } => layouts::softmax_axes(
                config,
                region,
                values[..].try_into()?,
                *input_scale,
                *output_scale,
                axes,
                *eps,
            )?,
            HybridOp::Output { decomp } => {
                layouts::output(config, region, values[..].try_into()?, *decomp)?
            }
            HybridOp::Greater => layouts::greater(config, region, values[..].try_into()?)?,
            HybridOp::GreaterEqual => {
                layouts::greater_equal(config, region, values[..].try_into()?)?
            }
            HybridOp::Less => layouts::less(config, region, values[..].try_into()?)?,
            HybridOp::LessEqual => layouts::less_equal(config, region, values[..].try_into()?)?,
            HybridOp::Equals => layouts::equals(config, region, values[..].try_into()?)?,
            HybridOp::TopK { dim, k, largest } => {
                layouts::topk_axes(config, region, values[..].try_into()?, *k, *dim, *largest)?
            }
            HybridOp::OneHot { dim, num_classes } => {
                layouts::one_hot_axis(config, region, values[..].try_into()?, *num_classes, *dim)?
            }
        }))
    }

    fn out_scale(&self, in_scales: Vec<crate::Scale>) -> Result<crate::Scale, CircuitError> {
        let scale = match self {
            HybridOp::Greater { .. }
            | HybridOp::GreaterEqual { .. }
            | HybridOp::Less { .. }
            | HybridOp::LessEqual { .. }
            | HybridOp::ReduceArgMax { .. }
            | HybridOp::OneHot { .. }
            | HybridOp::ReduceArgMin { .. } => 0,

            HybridOp::Recip { output_scale, .. } | HybridOp::Rsqrt { output_scale, .. } => {
                multiplier_to_scale(output_scale.0 as f64)
            }
            HybridOp::Softmax {
                output_scale,
                input_scale,
                ..
            } => multiplier_to_scale((output_scale.0 * input_scale.0) as f64),
            HybridOp::Ln {
                scale: output_scale,
                eps: _,
            } => 4 * multiplier_to_scale(output_scale.0 as f64),
            _ => in_scales[0],
        };
        Ok(scale)
    }

    fn clone_dyn(&self) -> Box<dyn Op<F>> {
        Box::new(self.clone()) // Forward to the derive(Clone) impl
    }
}

impl Hash for HybridOp {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            HybridOp::Ln { scale, eps } => {
                state.write_u8(0);
                scale.hash(state);
                // Convert f64 to u64 for hashing
                state.write_u64(eps.to_bits());
            }
            HybridOp::Rsqrt { input_scale, output_scale, eps } => {
                state.write_u8(1);
                input_scale.hash(state);
                output_scale.hash(state);
                state.write_u64(eps.to_bits());
            }
            HybridOp::Sqrt { scale } => {
                state.write_u8(2);
                scale.hash(state);
            }
            HybridOp::RoundHalfToEven { scale, legs } => {
                state.write_u8(3);
                scale.hash(state);
                legs.hash(state);
            }
            HybridOp::Ceil { scale, legs } => {
                state.write_u8(4);
                scale.hash(state);
                legs.hash(state);
            }
            HybridOp::Floor { scale, legs } => {
                state.write_u8(5);
                scale.hash(state);
                legs.hash(state);
            }
            HybridOp::Round { scale, legs } => {
                state.write_u8(6);
                scale.hash(state);
                legs.hash(state);
            }
            HybridOp::Recip { input_scale, output_scale, eps } => {
                state.write_u8(7);
                input_scale.hash(state);
                output_scale.hash(state);
                state.write_u64(eps.to_bits());
            }
            HybridOp::Div { denom } => {
                state.write_u8(8);
                denom.hash(state);
            }
            HybridOp::ReduceMax { axes } => {
                state.write_u8(9);
                axes.hash(state);
            }
            HybridOp::ReduceArgMax { dim } => {
                state.write_u8(10);
                dim.hash(state);
            }
            HybridOp::SumPool { padding, stride, kernel_shape, normalized, data_format } => {
                state.write_u8(11);
                padding.hash(state);
                stride.hash(state);
                kernel_shape.hash(state);
                normalized.hash(state);
                data_format.hash(state);
            }
            HybridOp::MaxPool { padding, stride, pool_dims, data_format } => {
                state.write_u8(12);
                padding.hash(state);
                stride.hash(state);
                pool_dims.hash(state);
                data_format.hash(state);
            }
            HybridOp::ReduceMin { axes } => {
                state.write_u8(13);
                axes.hash(state);
            }
            HybridOp::ReduceArgMin { dim } => {
                state.write_u8(14);
                dim.hash(state);
            }
            HybridOp::Max => {
                state.write_u8(15);
            }
            HybridOp::Min => {
                state.write_u8(16);
            }
            HybridOp::Softmax { input_scale, output_scale, axes, eps } => {
                state.write_u8(17);
                input_scale.hash(state);
                output_scale.hash(state);
                axes.hash(state);
                state.write_u64(eps.to_bits());
            }
            HybridOp::Output { decomp } => {
                state.write_u8(18);
                decomp.hash(state);
            }
            HybridOp::Greater => {
                state.write_u8(19);
            }
            HybridOp::GreaterEqual => {
                state.write_u8(20);
            }
            HybridOp::Less => {
                state.write_u8(21);
            }
            HybridOp::LessEqual => {
                state.write_u8(22);
            }
            HybridOp::Equals => {
                state.write_u8(23);
            }
            HybridOp::Gather { dim, constant_idx } => {
                state.write_u8(24);
                dim.hash(state);
                constant_idx.hash(state);
            }
            HybridOp::TopK { dim, k, largest } => {
                state.write_u8(25);
                dim.hash(state);
                k.hash(state);
                largest.hash(state);
            }
            HybridOp::OneHot { dim, num_classes } => {
                state.write_u8(26);
                dim.hash(state);
                num_classes.hash(state);
            }
        }
    }
}

impl PartialEq for HybridOp {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (HybridOp::Ln { scale: s1, eps: e1 }, HybridOp::Ln { scale: s2, eps: e2 }) => {
                s1 == s2 && e1.to_bits() == e2.to_bits()
            }
            (HybridOp::Rsqrt { input_scale: i1, output_scale: o1, eps: e1 }, 
             HybridOp::Rsqrt { input_scale: i2, output_scale: o2, eps: e2 }) => {
                i1 == i2 && o1 == o2 && e1.to_bits() == e2.to_bits()
            }
            (HybridOp::Sqrt { scale: s1 }, HybridOp::Sqrt { scale: s2 }) => s1 == s2,
            (HybridOp::RoundHalfToEven { scale: s1, legs: l1 }, 
             HybridOp::RoundHalfToEven { scale: s2, legs: l2 }) => s1 == s2 && l1 == l2,
            (HybridOp::Ceil { scale: s1, legs: l1 }, HybridOp::Ceil { scale: s2, legs: l2 }) => {
                s1 == s2 && l1 == l2
            }
            (HybridOp::Floor { scale: s1, legs: l1 }, HybridOp::Floor { scale: s2, legs: l2 }) => {
                s1 == s2 && l1 == l2
            }
            (HybridOp::Round { scale: s1, legs: l1 }, HybridOp::Round { scale: s2, legs: l2 }) => {
                s1 == s2 && l1 == l2
            }
            (HybridOp::Recip { input_scale: i1, output_scale: o1, eps: e1 }, 
             HybridOp::Recip { input_scale: i2, output_scale: o2, eps: e2 }) => {
                i1 == i2 && o1 == o2 && e1.to_bits() == e2.to_bits()
            }
            (HybridOp::Div { denom: d1 }, HybridOp::Div { denom: d2 }) => d1 == d2,
            (HybridOp::ReduceMax { axes: a1 }, HybridOp::ReduceMax { axes: a2 }) => a1 == a2,
            (HybridOp::ReduceArgMax { dim: d1 }, HybridOp::ReduceArgMax { dim: d2 }) => d1 == d2,
            (HybridOp::SumPool { padding: p1, stride: s1, kernel_shape: k1, normalized: n1, data_format: df1 }, 
             HybridOp::SumPool { padding: p2, stride: s2, kernel_shape: k2, normalized: n2, data_format: df2 }) => {
                p1 == p2 && s1 == s2 && k1 == k2 && n1 == n2 && df1 == df2
            }
            (HybridOp::MaxPool { padding: p1, stride: s1, pool_dims: pd1, data_format: df1 }, 
             HybridOp::MaxPool { padding: p2, stride: s2, pool_dims: pd2, data_format: df2 }) => {
                p1 == p2 && s1 == s2 && pd1 == pd2 && df1 == df2
            }
            (HybridOp::ReduceMin { axes: a1 }, HybridOp::ReduceMin { axes: a2 }) => a1 == a2,
            (HybridOp::ReduceArgMin { dim: d1 }, HybridOp::ReduceArgMin { dim: d2 }) => d1 == d2,
            (HybridOp::Max, HybridOp::Max) => true,
            (HybridOp::Min, HybridOp::Min) => true,
            (HybridOp::Softmax { input_scale: i1, output_scale: o1, axes: a1, eps: e1 }, 
             HybridOp::Softmax { input_scale: i2, output_scale: o2, axes: a2, eps: e2 }) => {
                i1 == i2 && o1 == o2 && a1 == a2 && e1.to_bits() == e2.to_bits()
            }
            (HybridOp::Output { decomp: d1 }, HybridOp::Output { decomp: d2 }) => d1 == d2,
            (HybridOp::Greater, HybridOp::Greater) => true,
            (HybridOp::GreaterEqual, HybridOp::GreaterEqual) => true,
            (HybridOp::Less, HybridOp::Less) => true,
            (HybridOp::LessEqual, HybridOp::LessEqual) => true,
            (HybridOp::Equals, HybridOp::Equals) => true,
            (HybridOp::Gather { dim: d1, constant_idx: c1 }, 
             HybridOp::Gather { dim: d2, constant_idx: c2 }) => d1 == d2 && c1 == c2,
            (HybridOp::TopK { dim: d1, k: k1, largest: l1 }, 
             HybridOp::TopK { dim: d2, k: k2, largest: l2 }) => d1 == d2 && k1 == k2 && l1 == l2,
            (HybridOp::OneHot { dim: d1, num_classes: n1 }, 
             HybridOp::OneHot { dim: d2, num_classes: n2 }) => d1 == d2 && n1 == n2,
            _ => false,
        }
    }
}
