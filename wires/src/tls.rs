//! The client's TLS, named once.

use std::sync::{Arc, OnceLock};

use rustls::RootCertStore;

use crate::{Error, Result};

/// **The provider: the process's, else aws-lc-rs's post-quantum default**
/// (solid #4004).
///
/// A provider endpoint is reached with hybrid post-quantum key exchange,
/// `X25519MLKEM768` offered first: harvest-now-decrypt-later is the exposure,
/// and `ring` has no ML-KEM, so this crate moved to `aws-lc-rs` with rustls's
/// `prefer-post-quantum`. Where the process has installed a default provider
/// (solid does, once, at boot, with its key exchange profile), that is the
/// one used, so the groups a caller chose are this wire's too; otherwise
/// aws-lc-rs's default. reqwest is taken with `rustls-no-provider` and handed
/// this config through `use_preconfigured_tls`, so no other crate's choice
/// leaks in.
pub(crate) fn provider() -> Arc<rustls::crypto::CryptoProvider> {
    let chosen = rustls::crypto::CryptoProvider::get_default()
        .cloned()
        .unwrap_or_else(|| Arc::new(rustls::crypto::aws_lc_rs::default_provider()));
    // **A classical provider is said, once** (S1 of llm-wires#12's read): a
    // process default with no ML-KEM group (ring, say) would turn every wire
    // classical with no sign of it.
    if !post_quantum(&chosen) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                "the process's TLS provider offers no ML-KEM key exchange: provider \
                 endpoints are reached with classical key exchange only"
            );
        });
    }
    chosen
}

/// **The key exchange groups a wire offers, in the order it offers them**
/// (solid #4004): the names rustls gives them (`X25519MLKEM768`, `X25519`,
/// …), for a caller that records or checks what its connections propose.
pub fn groups() -> Vec<String> {
    provider()
        .kx_groups
        .iter()
        .map(|g| format!("{:?}", g.name()))
        .collect()
}

/// Whether `provider` offers an ML-KEM group, hybrid or not.
fn post_quantum(provider: &rustls::crypto::CryptoProvider) -> bool {
    use rustls::NamedGroup;
    provider.kx_groups.iter().any(|g| {
        matches!(
            g.name(),
            NamedGroup::X25519MLKEM768
                | NamedGroup::secp256r1MLKEM768
                | NamedGroup::MLKEM768
                | NamedGroup::MLKEM1024
        )
    })
}

/// The client config every wire's reqwest client is built over.
pub(crate) fn client_config() -> Result<rustls::ClientConfig> {
    let provider = provider();
    let mut cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|_| {
            Error::Tls("the crypto provider does not have the default protocol versions".into())
        })?
        .with_root_certificates(roots()?)
        .with_no_client_auth();
    // What a provider endpoint is offered, in order — and this line is
    // load-bearing, not decoration: reqwest passes a *preconfigured* rustls
    // config through untouched, unlike its own branch, which fills the ALPN
    // list in for you. Delete it and there is no h2 at all.
    cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(cfg)
}

/// The box's trust store, read once per process.
///
/// A client is built per use — a credential rotates without a restart, so
/// nothing about a provider is cached — and reading and parsing the system
/// bundle on every `build` would put tens of milliseconds in front of every
/// call. The roots do not rotate on that timescale; the key does.
fn roots() -> Result<Arc<RootCertStore>> {
    static ROOTS: OnceLock<std::result::Result<Arc<RootCertStore>, String>> = OnceLock::new();
    ROOTS
        .get_or_init(|| {
            let found = rustls_native_certs::load_native_certs();
            let mut store = RootCertStore::empty();
            let (added, _) = store.add_parsable_certificates(found.certs);
            if added == 0 {
                let why = found
                    .errors
                    .first()
                    .map_or_else(|| "no certificates in it".to_string(), ToString::to_string);
                return Err(format!("the box has no usable trust store ({why})"));
            }
            Ok(Arc::new(store))
        })
        .clone()
        .map_err(Error::Tls)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Pin: a provider endpoint is offered hybrid post-quantum key exchange
    /// first** (solid #4004): with no process default installed, the client
    /// config's first group is `X25519MLKEM768`, with classical X25519 after
    /// it for a server that has no ML-KEM.
    #[test]
    fn a_provider_endpoint_is_offered_hybrid_post_quantum_first() {
        let cfg = client_config().unwrap();
        let groups: Vec<_> = cfg
            .crypto_provider()
            .kx_groups
            .iter()
            .map(|g| g.name())
            .collect();
        assert_eq!(groups[0], rustls::NamedGroup::X25519MLKEM768, "{groups:?}");
        assert!(groups.contains(&rustls::NamedGroup::X25519), "{groups:?}");
    }
}
