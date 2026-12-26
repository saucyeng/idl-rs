//! Math-channel expression engine — tokenizer, recursive-descent parser,
//! evaluator, and function set. Pure: data in, data out.

pub mod aggregate;
pub mod alias;
mod builtins;
pub mod catalog;
pub mod error;
pub mod eval;
pub mod parse;
pub mod registry;
pub mod resolve;
pub mod token;
pub mod units;
pub mod value;
pub mod variance_geom;
pub mod vector;

pub use alias::{
    math_name_migrations, migrate_body, migrate_cell_body, migrate_document, migrate_expression,
    AppliedRename, DocumentRename, MigrationKind, NameMigration,
};
pub use catalog::{math_builtin_catalog, MathBuiltin, MathBuiltinStatus};
pub use error::{MathEvalError, MathEvalErrorKind};
pub use eval::{
    eval_with, evaluate, evaluate_scalar, ChannelLookup, EvalOutput, LookupChannel, MathLapContext,
    MathOverlay,
};
pub use registry::{BuiltinMeta, Ctx, FromArg, IntoBuiltin, Registry, RegistryError};
pub use resolve::channel_refs;
pub use value::{ChannelValue, Value, ValueAxis, Vec3Value};

#[cfg(test)]
pub(crate) mod test_lookup;
#[cfg(test)]
mod tests_ahrs;
#[cfg(test)]
mod tests_parity;
#[cfg(test)]
mod tests_scipy_goldens;
