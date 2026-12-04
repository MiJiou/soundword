//! soundword 核心函式庫：解碼、辨識、輸出、模型管理。
//! 命令列版（`soundword`）與視窗版（`soundword-gui`）共用。

pub mod audio;
pub mod models;
pub mod output;
pub mod split;
pub mod transcribe;
