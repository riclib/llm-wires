//! **The process's provider is the wires' provider** (solid #4004, S1 of
//! llm-wires#12's read). Its own test binary, because `install_default` is
//! process-wide: a provider installed first, with its groups in an order of
//! its own, is the one a wire's client is built over.

use std::sync::Arc;

use llm_wires::Wire;
use wire_secret::Secret;

#[test]
fn a_process_default_provider_is_the_one_a_wire_uses() {
    let mut mine = rustls::crypto::aws_lc_rs::default_provider();
    mine.kx_groups = vec![
        rustls::crypto::aws_lc_rs::kx_group::X25519,
        rustls::crypto::aws_lc_rs::kx_group::X25519MLKEM768,
    ];
    let installed = Arc::new(mine);
    rustls::crypto::CryptoProvider::install_default((*installed).clone()).unwrap();
    // Building a client goes through `tls::provider()`; the order the process
    // chose is the one it reads.
    let _client = llm_wires::build(
        Wire::openai("https://localhost:1/v1", "gpt-4o"),
        Some(Secret::from("sk-test")),
    )
    .unwrap();
    assert_eq!(llm_wires::tls_groups(), ["X25519", "X25519MLKEM768"]);
}
