//! OCR Training Pipeline
//!
//! Exposes the CRNN trainer (FC-only and full-BPTT backprop on synthetic
//! data), the CTC loss, and the adaptive sampling policy used by the
//! `rsi_train` example. Loss / optimizer / augmentation / checkpoint
//! abstractions were speculative and have been removed until a concrete
//! second consumer arrives.

pub mod active;
pub mod crnn_trainer;
pub mod ctc;

pub use active::*;
pub use crnn_trainer::*;
pub use ctc::*;
