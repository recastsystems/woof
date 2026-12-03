//! Data tiles for the WOOF globe: a second output of the renderer, made from the same finished request and the
//! same colour bands as the PNG (see `rustwx_render::sink`). The browser colours them on the GPU with the
//! renderer's own band lists, so one product-table row drives the picture and the interactive layer alike.

pub mod codec;
pub mod coding;
pub mod cube;
pub mod levels;
pub mod marks;
pub mod pack;
pub mod parity;
pub mod samecheck;
pub mod sink;
pub mod texmap;

pub use sink::install_from_env;
