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
    // **What the endpoint agreed is said** (solid #4020): the first time a
    // host agrees a key exchange group, and whenever it moves, at INFO, so a
    // TLS-inspecting proxy answering classically for a provider is a line in
    // the caller's log. The store is rustls's own default, listened to.
    cfg.resumption = rustls::client::Resumption::store(Arc::new(Observed(Arc::new(
        rustls::client::ClientSessionMemoryCache::new(256),
    ))));
    Ok(cfg)
}

/// **The key exchange group `host` last agreed**, as a wire's handshake
/// told it (solid #4020); `None` before one has.
pub fn agreed(host: &str) -> Option<String> {
    seen().lock().ok()?.get(host).cloned()
}

fn seen() -> &'static std::sync::Mutex<std::collections::HashMap<String, String>> {
    static SEEN: OnceLock<std::sync::Mutex<std::collections::HashMap<String, String>>> =
        OnceLock::new();
    SEEN.get_or_init(Default::default)
}

/// Says `host` agreed `group`, once per host and group.
fn said(host: &rustls::pki_types::ServerName<'_>, group: &str, classical: bool) {
    let host = match host {
        rustls::pki_types::ServerName::DnsName(d) => d.as_ref().to_string(),
        rustls::pki_types::ServerName::IpAddress(ip) => std::net::IpAddr::from(*ip).to_string(),
        other => format!("{other:?}"),
    };
    let Ok(mut map) = seen().lock() else { return };
    if map.get(&host).map(String::as_str) == Some(group) {
        return;
    }
    if map.len() >= 4096 {
        map.clear();
    }
    map.insert(host.clone(), group.to_string());
    drop(map);
    match classical {
        true => tracing::info!(
            host,
            group,
            "TLS key exchange with {host}: {group}, classical (no ML-KEM: this connection has no \
             post-quantum protection)"
        ),
        false => tracing::info!(host, group, "TLS key exchange with {host}: {group}"),
    }
}

/// Whether `group` is ML-KEM, alone or hybrid.
fn post_quantum_group(group: rustls::NamedGroup) -> bool {
    use rustls::NamedGroup;
    matches!(
        group,
        NamedGroup::X25519MLKEM768
            | NamedGroup::secp256r1MLKEM768
            | NamedGroup::MLKEM768
            | NamedGroup::MLKEM1024
    )
}

/// rustls's session store, listened to: `set_kx_hint` is told the group a
/// server chose once a TLS 1.3 handshake is finished.
#[derive(Debug)]
struct Observed(Arc<dyn rustls::client::ClientSessionStore>);

impl rustls::client::ClientSessionStore for Observed {
    fn set_kx_hint(
        &self,
        server_name: rustls::pki_types::ServerName<'static>,
        group: rustls::NamedGroup,
    ) {
        said(
            &server_name,
            &format!("{group:?}"),
            !post_quantum_group(group),
        );
        self.0.set_kx_hint(server_name, group)
    }
    fn kx_hint(
        &self,
        server_name: &rustls::pki_types::ServerName<'_>,
    ) -> Option<rustls::NamedGroup> {
        self.0.kx_hint(server_name)
    }
    fn set_tls12_session(
        &self,
        server_name: rustls::pki_types::ServerName<'static>,
        value: rustls::client::Tls12ClientSessionValue,
    ) {
        said(&server_name, "TLS 1.2 ECDHE", true);
        self.0.set_tls12_session(server_name, value)
    }
    fn tls12_session(
        &self,
        server_name: &rustls::pki_types::ServerName<'_>,
    ) -> Option<rustls::client::Tls12ClientSessionValue> {
        self.0.tls12_session(server_name)
    }
    fn remove_tls12_session(&self, server_name: &rustls::pki_types::ServerName<'static>) {
        self.0.remove_tls12_session(server_name)
    }
    fn insert_tls13_ticket(
        &self,
        server_name: rustls::pki_types::ServerName<'static>,
        value: rustls::client::Tls13ClientSessionValue,
    ) {
        self.0.insert_tls13_ticket(server_name, value)
    }
    fn take_tls13_ticket(
        &self,
        server_name: &rustls::pki_types::ServerName<'static>,
    ) -> Option<rustls::client::Tls13ClientSessionValue> {
        self.0.take_tls13_ticket(server_name)
    }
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
