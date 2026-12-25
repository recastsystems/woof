//! Host lookup that does not wait out one lost question.
//!
//! The system's resolver sends a question to a name server and, when that
//! one datagram is lost, waits several seconds before it sends another. S3
//! names are valid for only a few seconds, so nearly every run asks anew and
//! a busy line loses a few questions in a hundred. Measured on a home line on
//! 23 Dec 2026: 78 of 776 lookups took over 1 s; a second ordinary lookup
//! begun after 1 s never answered before the first one (the resolver joins
//! the two), while a question put directly to the same name servers was
//! answered within 0.4 s in 74 of the 78.
//!
//! So a lookup here goes:
//!
//! 1. the ordinary lookup, as before; an answer within 1 s is used as it is;
//! 2. after 1 s the name is asked for again, directly at the name servers
//!    the system itself names (an ordinary second lookup where it names
//!    none); the first answer of either wins;
//! 3. when neither has answered after 2 s, a lookup inside [`fetch`] uses
//!    the last address a fetch succeeded with, if that was looked up at most
//!    10 minutes ago;
//! 4. without such an address the wait goes on to the caller's time limit
//!    and ends with the same error as before.
//!
//! The address decides only where the connection goes. The request, the name
//! in the TLS handshake and the certificate check still use the host name.
//! [`fetch`] is the other half: a fetch that fails after step 3 forgets the
//! old address and is made once more with a fresh lookup.

use std::cell::Cell;
use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use ureq::config::{Config, IpFamily};
use ureq::http::Uri;
use ureq::unversioned::resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver};
use ureq::unversioned::transport::{DefaultConnector, NextTimeout};

/// How long one question may go unanswered before the name is asked again.
const ASK_AGAIN_AFTER: Duration = Duration::from_secs(1);
/// When both tries count as failed and an old address may be used.
const OLD_ADDRESS_AFTER: Duration = Duration::from_secs(2);
/// The oldest lookup an address may come from when it is used again.
const OLD_ADDRESS_MAX_AGE_SECS: u64 = 600;
/// Name servers asked directly, at most.
const MAX_SERVERS: usize = 3;

thread_local! {
    /// Whether this thread is inside [`fetch`]. Only there is a failure at an
    /// old address made good, so only there is one used.
    static INSIDE_FETCH: Cell<bool> = const { Cell::new(false) };
}

type Answer = Result<Vec<SocketAddr>, ureq::Error>;

/// Where answers come from. Separate from the rules above so that the rules
/// can be tested without a network.
trait Ask: Send + Sync + std::fmt::Debug + 'static {
    /// The system's own lookup.
    fn ordinary(&self, uri: &Uri, config: &Config, timeout: NextTimeout) -> Answer;
    /// The name servers to ask directly; none means: ask the ordinary way.
    fn servers(&self) -> Vec<SocketAddr>;
    /// One direct question to one server.
    fn direct(&self, server: SocketAddr, host: &str, wait: Duration) -> io::Result<Vec<Ipv4Addr>>;
}

#[derive(Debug)]
struct Network;

impl Ask for Network {
    fn ordinary(&self, uri: &Uri, config: &Config, timeout: NextTimeout) -> Answer {
        DefaultResolver::default()
            .resolve(uri, config, timeout)
            .map(|found| found.to_vec())
    }

    fn servers(&self) -> Vec<SocketAddr> {
        // systemd-resolved puts itself into /etc/resolv.conf and lists the
        // servers it asks in its own file; asking it again is asking nobody.
        for file in ["/run/systemd/resolve/resolv.conf", "/etc/resolv.conf"] {
            if let Ok(text) = std::fs::read_to_string(file) {
                let found = name_servers(&text);
                if !found.is_empty() {
                    return found;
                }
            }
        }
        Vec::new()
    }

    fn direct(&self, server: SocketAddr, host: &str, wait: Duration) -> io::Result<Vec<Ipv4Addr>> {
        ask_server(server, host, wait)
    }
}

/// The addresses one host was last reached at.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Known {
    host_and_port: String,
    addresses: Vec<SocketAddr>,
    looked_up_unix: u64,
}

#[derive(Debug, Default)]
struct State {
    /// Lookups of this process that no successful fetch has confirmed yet.
    fresh: HashMap<String, Known>,
    /// Hosts now reached at an old address.
    old: Vec<String>,
    /// Set by the first failure at an old address: this process asks anew.
    no_old_addresses: bool,
}

#[derive(Debug)]
struct Names {
    ask: Arc<dyn Ask>,
    store: Option<PathBuf>,
    state: Mutex<State>,
}

/// The resolver of [`agent`].
#[derive(Debug, Clone)]
pub struct AskAgain(Arc<Names>);

fn shared() -> &'static Arc<Names> {
    static NAMES: OnceLock<Arc<Names>> = OnceLock::new();
    NAMES.get_or_init(|| Arc::new(Names::new(Arc::new(Network), store_dir())))
}

impl Default for AskAgain {
    fn default() -> Self {
        Self(shared().clone())
    }
}

/// Run one whole fetch (request and body). When it fails after an old
/// address was used, the old address is forgotten and the fetch is made once
/// more with the name asked for anew; any other failure is returned as it is.
///
/// [`crate::send`] does this for the request; a caller that reads the body
/// itself wraps the whole, so that a body cut off at an old address counts.
pub fn fetch<T, E>(operation: impl FnMut() -> Result<T, E>) -> Result<T, E> {
    shared().fetch(operation)
}

/// The agent for `config` with this crate's lookup.
pub fn agent(config: Config) -> ureq::Agent {
    ureq::Agent::with_parts(config, DefaultConnector::default(), AskAgain::default())
}

impl Resolver for AskAgain {
    fn resolve(
        &self,
        uri: &Uri,
        config: &Config,
        timeout: NextTimeout,
    ) -> Result<ResolvedSocketAddrs, ureq::Error> {
        let found = self.0.look_up(uri, config, timeout)?;
        let mut out = self.empty();
        // The client keeps 16 addresses; pushing more would panic.
        for address in found.into_iter().take(16) {
            out.push(address);
        }
        Ok(out)
    }
}

impl Names {
    fn new(ask: Arc<dyn Ask>, store: Option<PathBuf>) -> Self {
        Self {
            ask,
            store,
            state: Mutex::new(State::default()),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn look_up(&self, uri: &Uri, config: &Config, timeout: NextTimeout) -> Answer {
        let named = uri
            .scheme()
            .zip(uri.authority())
            .and_then(|(scheme, authority)| DefaultResolver::host_and_port(scheme, authority));
        let Some(host_and_port) = named else {
            return self.ask.ordinary(uri, config, timeout);
        };
        let begun = Instant::now();
        let limit = (*timeout.after).min(Duration::from_secs(3600));
        // This function keeps a sender, so the channel never closes early.
        let (send, receive) = mpsc::channel::<Answer>();
        let mut open = Open::default();

        self.ask_ordinary(&send, uri, config, timeout, &mut open);
        let mut found = open.wait(&receive, begun, ASK_AGAIN_AFTER.min(limit), false);
        if found.is_none() && limit > ASK_AGAIN_AFTER {
            self.ask_again(&send, uri, config, timeout, &mut open);
            found = open.wait(&receive, begun, OLD_ADDRESS_AFTER.min(limit), true);
        }
        if found.is_none() {
            if let Some(old) = self.old_address(&host_and_port) {
                let wanted: Vec<_> = config.ip_family().keep_wanted(old.into_iter()).collect();
                if !wanted.is_empty() {
                    self.state().old.push(host_and_port);
                    return Ok(wanted);
                }
            }
            found = open.wait(&receive, begun, limit, true);
        }
        match found {
            Some(addresses) => {
                let known = Known {
                    host_and_port: host_and_port.clone(),
                    addresses: addresses.clone(),
                    looked_up_unix: unix_now(),
                };
                self.state().fresh.insert(host_and_port, known);
                Ok(addresses)
            }
            None => Err(open.error.unwrap_or(ureq::Error::Timeout(timeout.reason))),
        }
    }

    fn ask_ordinary(
        &self,
        send: &Sender<Answer>,
        uri: &Uri,
        config: &Config,
        timeout: NextTimeout,
        open: &mut Open,
    ) {
        let (ask, send) = (self.ask.clone(), send.clone());
        let (uri, config) = (uri.clone(), config.clone());
        open.questions += 1;
        thread::spawn(move || send.send(ask.ordinary(&uri, &config, timeout)).ok());
    }

    fn ask_again(
        &self,
        send: &Sender<Answer>,
        uri: &Uri,
        config: &Config,
        timeout: NextTimeout,
        open: &mut Open,
    ) {
        let host = uri.host().unwrap_or_default().to_string();
        let port = uri
            .port_u16()
            .unwrap_or(if uri.scheme_str() == Some("http") { 80 } else { 443 });
        // The direct question asks for IPv4 addresses only.
        let servers = match config.ip_family() {
            IpFamily::Ipv6Only => Vec::new(),
            _ => self.ask.servers(),
        };
        if servers.is_empty() {
            self.ask_ordinary(send, uri, config, timeout, open);
            return;
        }
        for server in servers.into_iter().take(MAX_SERVERS) {
            let (ask, send, host) = (self.ask.clone(), send.clone(), host.clone());
            open.questions += 1;
            thread::spawn(move || {
                // A refusal here is no news to the caller: the error to
                // report is the ordinary lookup's.
                let found = ask
                    .direct(server, &host, OLD_ADDRESS_AFTER - ASK_AGAIN_AFTER)
                    .unwrap_or_default();
                send.send(Ok(found.into_iter().map(|ip| (ip, port).into()).collect()))
                    .ok()
            });
        }
    }

    fn fetch<T, E>(&self, mut operation: impl FnMut() -> Result<T, E>) -> Result<T, E> {
        let outer = INSIDE_FETCH.replace(true);
        let mut result = operation();
        if result.is_err() && self.forget_old_addresses() {
            result = operation();
        }
        INSIDE_FETCH.set(outer);
        if result.is_ok() {
            self.remember();
        }
        result
    }

    /// Keep what the successful fetch was reached at. An old address keeps
    /// the time of its lookup, so using it does not make it younger. A store
    /// that cannot be written costs only the next run's fallback.
    fn remember(&self) {
        let fresh = std::mem::take(&mut self.state().fresh);
        for known in fresh.values() {
            if let Some(path) = self.store_path(&known.host_and_port) {
                write_known(&path, known).ok();
            }
        }
    }

    /// Whether an old address was in use; it is then deleted, and none is
    /// used again by this process.
    fn forget_old_addresses(&self) -> bool {
        let mut state = self.state();
        let old = std::mem::take(&mut state.old);
        if old.is_empty() {
            return false;
        }
        state.no_old_addresses = true;
        drop(state);
        for host_and_port in old {
            if let Some(path) = self.store_path(&host_and_port) {
                std::fs::remove_file(path).ok();
            }
        }
        true
    }

    fn old_address(&self, host_and_port: &str) -> Option<Vec<SocketAddr>> {
        if !INSIDE_FETCH.get() || self.state().no_old_addresses {
            return None;
        }
        let text = std::fs::read(self.store_path(host_and_port)?).ok()?;
        let known: Known = serde_json::from_slice(&text).ok()?;
        let age = unix_now().checked_sub(known.looked_up_unix)?;
        let usable = known.host_and_port == host_and_port && age <= OLD_ADDRESS_MAX_AGE_SECS;
        (usable && !known.addresses.is_empty()).then_some(known.addresses)
    }

    fn store_path(&self, host_and_port: &str) -> Option<PathBuf> {
        let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '-');
        let (host, port) = host_and_port.rsplit_once(':')?;
        let named = !host.is_empty() && !host.starts_with('.') && host.chars().all(plain);
        let store = self.store.as_ref().filter(|_| named)?;
        Some(store.join(format!("{host}_{port}.json")))
    }
}

/// The questions still without an answer, and the first refusal.
#[derive(Debug, Default)]
struct Open {
    questions: usize,
    error: Option<ureq::Error>,
}

impl Open {
    /// The first answer that names an address, until `until` after `begun`.
    /// With `or_all_failed` the wait ends once no question is open.
    fn wait(
        &mut self,
        receive: &Receiver<Answer>,
        begun: Instant,
        until: Duration,
        or_all_failed: bool,
    ) -> Option<Vec<SocketAddr>> {
        while !(or_all_failed && self.questions == 0) {
            let left = until.saturating_sub(begun.elapsed());
            match receive.recv_timeout(left) {
                Ok(answer) => {
                    self.questions = self.questions.saturating_sub(1);
                    match answer {
                        Ok(found) if !found.is_empty() => return Some(found),
                        Ok(_) => {}
                        Err(error) => {
                            self.error.get_or_insert(error);
                        }
                    }
                }
                Err(_) => return None,
            }
        }
        None
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// The user's own cache directory: an address another user could plant would
/// still fail the certificate check, but it would cost the fetch.
fn store_dir() -> Option<PathBuf> {
    let set = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
    let base = set("XDG_CACHE_HOME")
        .or_else(|| set("LOCALAPPDATA"))
        .map(PathBuf::from)
        .or_else(|| set("HOME").map(|home| PathBuf::from(home).join(".cache")))?;
    base.is_absolute()
        .then(|| base.join("gpuwm").join("last-addresses"))
}

fn write_known(path: &Path, known: &Known) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&temporary, serde_json::to_vec(known)?)?;
    std::fs::rename(&temporary, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&temporary);
    })
}

/// The `nameserver` lines of a resolv.conf.
fn name_servers(text: &str) -> Vec<SocketAddr> {
    text.lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            (words.next()? == "nameserver").then_some(())?;
            Some(SocketAddr::new(words.next()?.parse::<IpAddr>().ok()?, 53))
        })
        .collect()
}

/// One question for the IPv4 addresses of `host`, one answer.
fn ask_server(server: SocketAddr, host: &str, wait: Duration) -> io::Result<Vec<Ipv4Addr>> {
    let id = RandomState::new().build_hasher().finish() as u16;
    let question = question(id, host)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "not a host name"))?;
    let any: SocketAddr = match server {
        SocketAddr::V4(_) => (Ipv4Addr::UNSPECIFIED, 0).into(),
        SocketAddr::V6(_) => (std::net::Ipv6Addr::UNSPECIFIED, 0).into(),
    };
    let socket = UdpSocket::bind(any)?;
    // Connected, so that only this server's datagrams are received.
    socket.connect(server)?;
    socket.send(&question)?;
    let begun = Instant::now();
    let mut buffer = [0u8; 1500];
    loop {
        let left = wait.saturating_sub(begun.elapsed());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        socket.set_read_timeout(Some(left))?;
        let size = socket.recv(&mut buffer)?;
        let message = &buffer[..size];
        // Anything that does not repeat this question is not its answer.
        if message.len() < question.len()
            || message[..2] != question[..2]
            || message[2] & 0x80 == 0
            || !message[12..question.len()].eq_ignore_ascii_case(&question[12..])
        {
            continue;
        }
        return addresses(message, question.len(), host)
            .filter(|found| !found.is_empty())
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no address in the answer"));
    }
}

/// A recursive question of type A, class IN.
fn question(id: u16, host: &str) -> Option<Vec<u8>> {
    let host = host.trim_end_matches('.');
    if host.is_empty() || host.len() > 253 || !host.is_ascii() {
        return None;
    }
    let mut out = Vec::with_capacity(host.len() + 18);
    out.extend_from_slice(&id.to_be_bytes());
    out.extend_from_slice(&[1, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
    for label in host.split('.') {
        if label.is_empty() || label.len() > 63 {
            return None;
        }
        out.push(label.len() as u8);
        out.extend_from_slice(label.as_bytes());
    }
    out.extend_from_slice(&[0, 0, 1, 0, 1]);
    Some(out)
}

/// The IPv4 addresses an answer gives for `host`, following its aliases.
/// `None` for a refusal, a cut-off answer or one that cannot be read.
fn addresses(message: &[u8], mut at: usize, host: &str) -> Option<Vec<Ipv4Addr>> {
    let word = |at: usize| Some(u16::from_be_bytes([*message.get(at)?, *message.get(at + 1)?]));
    let (cut_off, refusal) = (message.get(2)? & 0x02, message.get(3)? & 0x0f);
    if cut_off != 0 || refusal != 0 || word(4)? != 1 {
        return None;
    }
    let mut name = host.trim_end_matches('.').to_ascii_lowercase();
    let mut out = Vec::new();
    for _ in 0..word(6)? {
        let (owner, next) = read_name(message, at)?;
        let (kind, class, size) = (word(next)?, word(next + 2)?, usize::from(word(next + 8)?));
        let data = message.get(next + 10..next + 10 + size)?;
        if owner == name && class == 1 {
            match kind {
                1 => out.push(Ipv4Addr::from(<[u8; 4]>::try_from(data).ok()?)),
                5 => name = read_name(message, next + 10)?.0,
                _ => {}
            }
        }
        at = next + 10 + size;
    }
    Some(out)
}

/// A name in lower case and the place after it. Pointers may only lead
/// backwards, so a message cannot send the reader round in circles.
fn read_name(message: &[u8], start: usize) -> Option<(String, usize)> {
    let mut name = String::new();
    let (mut at, mut after, mut lowest) = (start, None, start);
    loop {
        let size = usize::from(*message.get(at)?);
        match size {
            0 => return Some((name, after.unwrap_or(at + 1))),
            1..=63 => {
                let label = message.get(at + 1..at + 1 + size)?;
                if !name.is_empty() {
                    name.push('.');
                }
                name.extend(label.iter().map(|b| b.to_ascii_lowercase() as char));
                at += 1 + size;
            }
            192..=255 => {
                let target = (size & 0x3f) << 8 | usize::from(*message.get(at + 1)?);
                after.get_or_insert(at + 2);
                if target >= lowest {
                    return None;
                }
                (at, lowest) = (target, target);
            }
            _ => return None,
        }
        if name.len() > 255 {
            return None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use ureq::Timeout;

    const HOST: &str = "bucket.example.org";
    const KEY: &str = "bucket.example.org:443";

    fn at(last: u8) -> SocketAddr {
        SocketAddr::from(([192, 0, 2, last], 443))
    }

    /// Stand-in for the network: each kind of question answers after its
    /// delay, `None` never answers in time.
    #[derive(Debug, Default)]
    struct Fake {
        ordinary: Option<(u64, Option<u8>)>,
        direct: Option<(u64, u8)>,
        no_servers: bool,
        ordinary_asked: AtomicUsize,
        direct_asked: AtomicUsize,
    }

    impl Ask for Fake {
        fn ordinary(&self, _: &Uri, _: &Config, timeout: NextTimeout) -> Answer {
            self.ordinary_asked.fetch_add(1, Ordering::SeqCst);
            let Some((after, answer)) = self.ordinary else {
                thread::sleep(*timeout.after);
                return Err(ureq::Error::Timeout(timeout.reason));
            };
            thread::sleep(Duration::from_millis(after));
            answer.map(|last| vec![at(last)]).ok_or(ureq::Error::HostNotFound)
        }

        fn servers(&self) -> Vec<SocketAddr> {
            let some = if self.no_servers { 0 } else { 2 };
            vec![SocketAddr::from(([192, 0, 2, 53], 53)); some]
        }

        fn direct(&self, _: SocketAddr, host: &str, wait: Duration) -> io::Result<Vec<Ipv4Addr>> {
            assert_eq!(host, HOST);
            self.direct_asked.fetch_add(1, Ordering::SeqCst);
            let Some((after, last)) = self.direct else {
                thread::sleep(wait);
                return Err(io::ErrorKind::TimedOut.into());
            };
            thread::sleep(Duration::from_millis(after));
            Ok(vec![Ipv4Addr::new(192, 0, 2, last)])
        }
    }

    struct Bench {
        names: Names,
        fake: Arc<Fake>,
        dir: PathBuf,
    }

    impl Bench {
        fn new(name: &str, fake: Fake) -> Self {
            let dir = std::env::temp_dir().join(format!("names-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let fake = Arc::new(fake);
            let names = Names::new(fake.clone(), Some(dir.clone()));
            Self { names, fake, dir }
        }

        fn keep(&self, last: u8, age: u64) {
            let known = Known {
                host_and_port: KEY.into(),
                addresses: vec![at(last)],
                looked_up_unix: unix_now() - age,
            };
            write_known(&self.names.store_path(KEY).unwrap(), &known).unwrap();
        }

        fn fetch<T>(
            &self,
            operation: impl FnMut() -> Result<T, Box<dyn Error>>,
        ) -> Result<T, Box<dyn Error>> {
            self.names.fetch(operation)
        }

        fn kept(&self) -> Option<Known> {
            serde_json::from_slice(&std::fs::read(self.names.store_path(KEY)?).ok()?).ok()
        }

        /// The same as part of a fetch.
        fn look_up_inside(&self, limit: u64) -> (Answer, f64) {
            let outer = INSIDE_FETCH.replace(true);
            let out = self.look_up(limit);
            INSIDE_FETCH.set(outer);
            out
        }

        /// The answer and the seconds it took.
        fn look_up(&self, limit: u64) -> (Answer, f64) {
            let begun = Instant::now();
            let timeout = NextTimeout {
                after: Duration::from_secs(limit).into(),
                reason: Timeout::Resolve,
            };
            let uri: Uri = format!("https://{HOST}/key").parse().unwrap();
            let answer = self.names.look_up(&uri, &Config::default(), timeout);
            (answer, begun.elapsed().as_secs_f64())
        }
    }

    impl Drop for Bench {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn a_quick_answer_is_used_and_nobody_else_is_asked() {
        let bench = Bench::new("quick", Fake { ordinary: Some((20, Some(1))), ..Fake::default() });
        bench.keep(9, 30);
        let (answer, seconds) = bench.look_up_inside(10);
        assert_eq!(answer.unwrap(), vec![at(1)]);
        assert!(seconds < 0.9, "{seconds}");
        assert_eq!(bench.fake.direct_asked.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_lost_question_is_asked_again_after_one_second() {
        let bench = Bench::new("again", Fake { direct: Some((20, 2)), ..Fake::default() });
        bench.keep(9, 30);
        let (answer, seconds) = bench.look_up_inside(10);
        assert_eq!(answer.unwrap(), vec![at(2)], "an answer goes before the old address");
        assert!((1.0..1.8).contains(&seconds), "{seconds}");
    }

    #[test]
    fn a_refused_question_is_asked_again_too() {
        let fake = Fake { ordinary: Some((5, None)), direct: Some((20, 2)), ..Fake::default() };
        let (answer, seconds) = Bench::new("refused", fake).look_up(10);
        assert_eq!(answer.unwrap(), vec![at(2)]);
        assert!((1.0..1.8).contains(&seconds), "{seconds}");
    }

    #[test]
    fn without_name_servers_the_second_question_is_an_ordinary_one() {
        let fake = Fake { ordinary: Some((1300, Some(3))), no_servers: true, ..Fake::default() };
        let bench = Bench::new("noservers", fake);
        assert_eq!(bench.look_up(10).0.unwrap(), vec![at(3)]);
        assert_eq!(bench.fake.ordinary_asked.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn the_old_address_is_used_only_after_both_tries_and_up_to_ten_minutes() {
        let bench = Bench::new("old", Fake::default());
        bench.keep(9, 500);
        let (answer, seconds) = bench.look_up_inside(4);
        assert_eq!(answer.unwrap(), vec![at(9)]);
        assert!((1.9..3.0).contains(&seconds), "{seconds}");
        assert!(bench.look_up(3).0.is_err(), "outside a fetch nothing old is used");
        bench.keep(9, 700);
        let (answer, seconds) = bench.look_up_inside(3);
        assert!(matches!(answer, Err(ureq::Error::Timeout(Timeout::Resolve))));
        assert!((2.9..4.0).contains(&seconds), "{seconds}");
    }

    #[test]
    fn an_answer_after_the_second_try_still_counts_when_nothing_is_kept() {
        let bench = Bench::new("late", Fake { ordinary: Some((2600, Some(4))), ..Fake::default() });
        assert_eq!(bench.look_up(10).0.unwrap(), vec![at(4)]);
    }

    #[test]
    fn a_host_that_does_not_exist_ends_with_the_ordinary_error() {
        let bench = Bench::new("nohost", Fake { ordinary: Some((5, None)), ..Fake::default() });
        let (answer, seconds) = bench.look_up(10);
        assert!(matches!(answer, Err(ureq::Error::HostNotFound)));
        assert!(seconds < 3.0, "{seconds}");
    }

    #[test]
    fn only_a_successful_fetch_is_kept_and_an_old_address_does_not_get_younger() {
        let bench = Bench::new("keep", Fake { ordinary: Some((5, Some(5))), ..Fake::default() });
        let failed: Result<(), _> = bench.fetch(|| {
            bench.look_up(10).0?;
            Err("no".into())
        });
        assert!(failed.is_err() && bench.kept().is_none());
        bench.fetch(|| Ok(bench.look_up(10).0?)).unwrap();
        assert_eq!(bench.kept().unwrap().addresses, vec![at(5)]);

        let bench = Bench::new("age", Fake::default());
        bench.keep(9, 400);
        let before = bench.kept();
        bench.fetch(|| Ok(bench.look_up(10).0?)).unwrap();
        assert_eq!(bench.kept(), before);
    }

    #[test]
    fn a_fetch_that_fails_at_the_old_address_asks_for_the_name_anew() {
        let bench = Bench::new("anew", Fake { ordinary: Some((2600, Some(6))), ..Fake::default() });
        bench.keep(9, 60);
        let mut seen = Vec::new();
        let got = bench.fetch(|| {
            let found = bench.look_up(10).0?;
            seen.push(found[0]);
            if found[0] == at(9) { Err("connection refused".into()) } else { Ok(found[0]) }
        });
        assert_eq!(got.unwrap(), at(6));
        assert_eq!(seen, vec![at(9), at(6)]);
        assert_eq!(bench.kept().unwrap().addresses, vec![at(6)]);
    }

    #[test]
    fn a_fetch_that_fails_at_a_fresh_address_is_not_repeated() {
        let bench = Bench::new("once", Fake { ordinary: Some((5, Some(7))), ..Fake::default() });
        let mut calls = 0;
        let got: Result<(), _> = bench.fetch(|| {
            calls += 1;
            bench.look_up(10).0?;
            Err("404".into())
        });
        assert_eq!((got.unwrap_err().to_string(), calls), ("404".into(), 1));
    }

    #[test]
    fn a_kept_file_must_name_the_host_and_not_come_from_the_future() {
        let bench = Bench::new("file", Fake::default());
        let path = bench.names.store_path(KEY).unwrap();
        let mut known = Known {
            host_and_port: "other.example.org:443".into(),
            addresses: vec![at(9)],
            looked_up_unix: unix_now(),
        };
        write_known(&path, &known).unwrap();
        INSIDE_FETCH.set(true);
        assert_eq!(bench.names.old_address(KEY), None);
        known = Known { host_and_port: KEY.into(), looked_up_unix: unix_now() + 900, ..known };
        write_known(&path, &known).unwrap();
        assert_eq!(bench.names.old_address(KEY), None);
        std::fs::write(&path, b"{").unwrap();
        assert_eq!(bench.names.old_address(KEY), None);
        bench.keep(9, 10);
        assert_eq!(bench.names.old_address(KEY), Some(vec![at(9)]));
        INSIDE_FETCH.set(false);
        assert_eq!(bench.names.store_path("../../x:443"), None);
        assert_eq!(bench.names.store_path("..:443"), None);
    }

    /// question + CNAME to alias.example.org + two A records of the alias +
    /// one A record of a name nobody asked for.
    fn an_answer() -> Vec<u8> {
        let mut m = question(7, HOST).unwrap();
        (m[2], m[3], m[7]) = (0x81, 0x80, 4);
        let alias = m.len() + 12;
        m.extend_from_slice(&[0xc0, 12, 0, 5, 0, 1, 0, 0, 0, 5, 0, 8]);
        m.extend_from_slice(&[5, b'a', b'L', b'i', b'a', b's', 0xc0, 19]);
        for last in [1, 2] {
            m.extend_from_slice(&[0xc0, alias as u8, 0, 1, 0, 1, 0, 0, 0, 5, 0, 4, 192, 0, 2, last]);
        }
        m.extend_from_slice(&[1, b'x', 0, 0, 1, 0, 1, 0, 0, 0, 5, 0, 4, 10, 0, 0, 1]);
        m
    }

    #[test]
    fn an_answer_is_read_through_its_alias() {
        let m = an_answer();
        let start = question(7, HOST).unwrap().len();
        let want = vec![Ipv4Addr::new(192, 0, 2, 1), Ipv4Addr::new(192, 0, 2, 2)];
        assert_eq!(addresses(&m, start, HOST), Some(want));
        for size in 0..m.len() {
            assert_eq!(addresses(&m[..size], start, HOST), None, "cut at {size}");
        }
        for (byte, bits) in [(2, 0x02), (3, 0x03)] {
            let mut bad = m.clone();
            bad[byte] |= bits;
            assert_eq!(addresses(&bad, start, HOST), None);
        }
    }

    #[test]
    fn a_name_that_points_at_itself_is_refused() {
        assert_eq!(read_name(&[0xc0, 0], 0), None);
        assert_eq!(read_name(&[1, b'a', 0xc0, 0], 2), None);
        assert_eq!(question(1, "a..b"), None);
        assert_eq!(question(1, &"a".repeat(64)), None);
    }

    #[test]
    fn the_name_servers_are_read_from_the_systems_file() {
        let text = "# nameserver 10.0.0.1\nnameserver 192.0.2.53\nsearch .\nnameserver 2001:db8::1\nnameserver x\n";
        let want: Vec<SocketAddr> = vec!["192.0.2.53:53".parse().unwrap(), "[2001:db8::1]:53".parse().unwrap()];
        assert_eq!(name_servers(text), want);
    }

    #[test]
    fn a_direct_question_takes_only_its_own_answer() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let address = server.local_addr().unwrap();
        let answering = thread::spawn(move || {
            let mut buffer = [0u8; 512];
            let (size, from) = server.recv_from(&mut buffer).unwrap();
            let mut answer = an_answer();
            answer[..2].copy_from_slice(&buffer[..2]);
            let mut other = answer.clone();
            other[0] ^= 0xff;
            server.send_to(&other, from).unwrap();
            server.send_to(&buffer[..size], from).unwrap();
            server.send_to(&answer, from).unwrap();
        });
        let found = ask_server(address, HOST, Duration::from_secs(5)).unwrap();
        assert_eq!(found.len(), 2);
        answering.join().unwrap();
        let silent = UdpSocket::bind("127.0.0.1:0").unwrap();
        let nothing = ask_server(silent.local_addr().unwrap(), HOST, Duration::from_millis(100));
        assert!(nothing.is_err());
    }
}
