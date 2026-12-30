//! IBus over D-Bus, the way GTK and Qt speak to it. Its bridge for X11 (`ibus-x11`, XIM) loses the end of whatever
//! ends in something other than ASCII in the versions Ubuntu 26.04 ships, which is most words of Vietnamese and all of
//! Chinese and Japanese.

use anyhow::Context as _;
use ashpd::zbus::{
    self, Connection, MessageStream,
    message::{Message, Type},
    zvariant::{OwnedObjectPath, OwnedValue, Structure, Value},
};
use calloop::channel::Sender;
use futures::StreamExt as _;
use smol::channel::Receiver;
use std::{
    cell::Cell,
    collections::VecDeque,
    future::pending,
    num::NonZeroU32,
    time::{Duration, Instant},
};
use x11rb::protocol::xproto::KeyPressEvent;

const PORTAL: &str = "org.freedesktop.portal.IBus";
const PORTAL_PATH: &str = "/org/freedesktop/IBus";
const PORTAL_INTERFACE: &str = "org.freedesktop.IBus.Portal";
const CONTEXT: &str = "org.freedesktop.IBus.InputContext";
/// The word that is being made is shown in the text itself, and the focus is told.
const CAPABILITIES: u32 = 1 | 1 << 3;
const RELEASED: u32 = 1 << 30;
/// Shift, Lock, Control and Mod1 to Mod5, which X11 and IBus number alike.
const MODIFIERS: u32 = 0xff;
/// A key IBus has said nothing about for this long is typed as it is.
const PATIENCE: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, Debug)]
pub(crate) struct Key {
    pub(crate) event: KeyPressEvent,
    pub(crate) is_press: bool,
    pub(crate) keysym: u32,
}

enum Command {
    Key(Key),
    FocusIn,
    FocusOut,
    Reset,
    Cursor([i32; 4]),
}

#[derive(Debug)]
pub(crate) enum IbusEvent {
    Ready,
    /// There is none after all.
    Missing,
    /// What became of a key, in the order they were pressed. One that is not taken is for the window.
    Key {
        key: Key,
        taken: bool,
    },
    Commit(String),
    /// `keeps`: it stays in the text when it is left as it is, and goes otherwise.
    Preedit {
        text: String,
        keeps: bool,
    },
    /// The input method presses a key itself.
    Forward {
        keycode: u8,
        state: u16,
        is_press: bool,
    },
}

/// The side of the event loop.
pub(crate) struct Ibus {
    commands: smol::channel::Sender<Command>,
    cursor: Cell<Option<[i32; 4]>>,
}

impl Ibus {
    pub(crate) fn connect(events: Sender<IbusEvent>, executor: &gpui::BackgroundExecutor) -> Self {
        let (commands, received) = smol::channel::unbounded();
        executor
            .spawn(async move {
                if let Err(error) = serve(&received, &events).await {
                    log::warn!("IBus: {error:#}");
                    let _ = events.send(IbusEvent::Missing);
                }
            })
            .detach();
        Self {
            commands,
            cursor: Cell::new(None),
        }
    }

    fn tell(&self, command: Command) {
        // Whoever took them has ended, and said so.
        let _ = self.commands.try_send(command);
    }

    pub(crate) fn key(&self, key: Key) {
        self.tell(Command::Key(key));
    }

    pub(crate) fn focus(&self, is_in: bool) {
        self.cursor.set(None);
        self.tell(if is_in {
            Command::FocusIn
        } else {
            Command::FocusOut
        });
    }

    pub(crate) fn reset(&self) {
        self.tell(Command::Reset);
    }

    /// Where the text cursor is on the screen, for the window with the choices.
    pub(crate) fn cursor(&self, place: [i32; 4]) {
        if self.cursor.replace(Some(place)) != Some(place) {
            self.tell(Command::Cursor(place));
        }
    }
}

/// Keys that wait for their answer. They go on in the order they came, whichever is answered first.
struct Waiting<K>(VecDeque<(NonZeroU32, Instant, K, Option<bool>)>);

impl<K> Waiting<K> {
    fn push(&mut self, serial: NonZeroU32, now: Instant, key: K) {
        self.0.push_back((serial, now, key, None));
    }

    fn answer(&mut self, serial: NonZeroU32, taken: bool) -> bool {
        let asked = self.0.iter_mut().find(|(asked, ..)| *asked == serial);
        asked.is_some_and(|(.., answer)| answer.replace(taken).is_none())
    }

    fn next(&mut self, now: Instant) -> Option<(K, bool)> {
        let (_, sent, _, answer) = self.0.front()?;
        let late = now.duration_since(*sent) >= PATIENCE;
        let taken = answer.or(late.then_some(false))?;
        self.0.pop_front().map(|(.., key, _)| (key, taken))
    }

    fn until(&self) -> Option<Instant> {
        self.0.front().map(|(_, sent, ..)| *sent + PATIENCE)
    }
}

async fn create(connection: &Connection) -> anyhow::Result<OwnedObjectPath> {
    let reply = connection
        .call_method(
            Some(PORTAL),
            PORTAL_PATH,
            Some(PORTAL_INTERFACE),
            "CreateInputContext",
            &"gpui",
        )
        .await?;
    let path: OwnedObjectPath = reply.body().deserialize()?;
    tell(connection, &path, "SetCapabilities", &CAPABILITIES).await?;
    // Else IBus commits the word that is being made whenever it is reset, after it was left in the text here.
    let keeps = Value::from(Structure::from((true,)));
    connection
        .call_method(
            Some(PORTAL),
            &path,
            Some("org.freedesktop.DBus.Properties"),
            "Set",
            &(CONTEXT, "ClientCommitPreedit", keeps),
        )
        .await?;
    Ok(path)
}

/// Calls `method` and gives the number its answer will have.
async fn tell<B: zbus::export::serde::Serialize + zbus::zvariant::DynamicType>(
    connection: &Connection,
    path: &OwnedObjectPath,
    method: &str,
    body: &B,
) -> zbus::Result<NonZeroU32> {
    let message = Message::method_call(path, method)?
        .destination(PORTAL)?
        .interface(CONTEXT)?
        .build(body)?;
    connection.send(&message).await?;
    Ok(message.primary_header().serial_num())
}

enum Next {
    Command(Option<Command>),
    Message(Option<zbus::Result<Message>>),
    Late,
}

/// Ends without an error once nobody has anything to say any more.
async fn serve(commands: &Receiver<Command>, events: &Sender<IbusEvent>) -> anyhow::Result<()> {
    let connection = Connection::session().await?;
    let mut messages = MessageStream::from(&connection);
    let mut path = create(&connection).await.context("no input context")?;
    let mut created = Instant::now();
    let mut waiting = Waiting(VecDeque::new());
    let (mut focused, mut shown, mut keeps) = (false, String::new(), false);
    let _ = events.send(IbusEvent::Ready);
    loop {
        let late = async {
            match waiting.until() {
                Some(until) => {
                    smol::Timer::at(until).await;
                }
                None => pending::<()>().await,
            }
            Next::Late
        };
        let command = async { Next::Command(commands.recv().await.ok()) };
        let message = async { Next::Message(messages.next().await) };
        match smol::future::or(message, smol::future::or(command, late)).await {
            Next::Command(None) => return Ok(()),
            Next::Command(Some(command)) => {
                match command {
                    Command::Key(key) => {
                        let state = u32::from(u16::from(key.event.state)) & MODIFIERS
                            | if key.is_press { 0 } else { RELEASED };
                        let code = u32::from(key.event.detail).saturating_sub(8);
                        let body = (key.keysym, code, state);
                        let serial = tell(&connection, &path, "ProcessKeyEvent", &body).await?;
                        waiting.push(serial, Instant::now(), key);
                    }
                    Command::FocusIn | Command::FocusOut => {
                        focused = matches!(command, Command::FocusIn);
                        let method = if focused { "FocusIn" } else { "FocusOut" };
                        tell(&connection, &path, method, &()).await?;
                    }
                    Command::Reset => {
                        tell(&connection, &path, "Reset", &()).await?;
                    }
                    Command::Cursor([x, y, width, height]) => {
                        let body = (x, y, width, height);
                        tell(&connection, &path, "SetCursorLocation", &body).await?;
                    }
                };
            }
            Next::Message(None) => anyhow::bail!("the session bus is gone"),
            Next::Message(Some(message)) => {
                let message = message?;
                let header = message.header();
                match header.message_type() {
                    kind @ (Type::MethodReturn | Type::Error) => {
                        let taken = message.body().deserialize::<bool>();
                        let is_lost = kind == Type::Error;
                        let was_key = header.reply_serial().is_some_and(|serial| {
                            waiting.answer(serial, !is_lost && taken.unwrap_or(false))
                        });
                        // IBus was started again, and knows nothing of the context.
                        if was_key && is_lost && created.elapsed() > PATIENCE {
                            match create(&connection).await {
                                Ok(new) => path = new,
                                Err(error) => log::warn!("IBus: {error:#}"),
                            }
                            created = Instant::now();
                            if focused {
                                tell(&connection, &path, "FocusIn", &()).await?;
                            }
                        }
                    }
                    Type::Signal if header.path() == Some(&*path) => {
                        let member = header.member().map(|member| member.as_str());
                        let said =
                            signal(member.unwrap_or_default(), &message, &mut shown, &mut keeps);
                        match said {
                            Ok(Some(event)) => drop(events.send(event)),
                            Ok(None) => {}
                            Err(error) => log::warn!("IBus: {error:#}"),
                        }
                    }
                    _ => {}
                }
            }
            Next::Late => {}
        }
        while let Some((key, taken)) = waiting.next(Instant::now()) {
            let _ = events.send(IbusEvent::Key { key, taken });
        }
    }
}

/// `shown`: the word that is being made. Some input methods hide it and show it again without repeating it.
fn signal(
    member: &str,
    message: &Message,
    shown: &mut String,
    keeps: &mut bool,
) -> anyhow::Result<Option<IbusEvent>> {
    let body = message.body();
    let preedit = |text: &str, keeps: bool| {
        Some(IbusEvent::Preedit {
            text: text.into(),
            keeps,
        })
    };
    Ok(match member {
        "CommitText" => {
            let value: OwnedValue = body.deserialize()?;
            Some(IbusEvent::Commit(text(&value)?))
        }
        "UpdatePreeditText" | "UpdatePreeditTextWithMode" => {
            let (value, visible) = if member == "UpdatePreeditText" {
                let (value, _, visible): (OwnedValue, u32, bool) = body.deserialize()?;
                (value, visible)
            } else {
                let (value, _, visible, mode): (OwnedValue, u32, bool, u32) = body.deserialize()?;
                // IBUS_ENGINE_PREEDIT_COMMIT
                *keeps = mode == 1;
                (value, visible)
            };
            *shown = text(&value)?;
            preedit(if visible { shown.as_str() } else { "" }, *keeps)
        }
        "ShowPreeditText" => preedit(shown.as_str(), *keeps),
        "HidePreeditText" => preedit("", *keeps),
        "ForwardKeyEvent" => {
            let (_, keycode, state): (u32, u32, u32) = body.deserialize()?;
            u8::try_from(keycode.saturating_add(8))
                .ok()
                .map(|keycode| IbusEvent::Forward {
                    keycode,
                    state: (state & MODIFIERS) as u16,
                    is_press: state & RELEASED == 0,
                })
        }
        _ => None,
    })
}

/// An IBusText is a structure of its own name, what is attached to it, the text and how that looks.
fn text(value: &Value<'_>) -> anyhow::Result<String> {
    let mut value = value;
    while let Value::Value(inner) = value {
        value = inner;
    }
    let Value::Structure(structure) = value else {
        anyhow::bail!("a text that is none");
    };
    match structure.fields().get(2) {
        Some(Value::Str(text)) => Ok(text.to_string()),
        _ => anyhow::bail!("a text without one"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn keys_go_on_in_the_order_they_were_pressed() {
        let serial = |number| NonZeroU32::new(number).unwrap();
        let start = Instant::now();
        let mut waiting = Waiting(VecDeque::new());
        for (number, key) in [(5, 'a'), (6, 'b'), (7, 'c')] {
            waiting.push(serial(number), start, key);
        }
        assert!(waiting.answer(serial(6), true));
        assert_eq!(waiting.next(start), None);
        assert!(waiting.answer(serial(5), false));
        assert_eq!(waiting.next(start), Some(('a', false)));
        assert_eq!(waiting.next(start), Some(('b', true)));
        assert_eq!(waiting.next(start), None);
        // Nobody answers, and it is typed as it is. An answer that comes after that is for nothing.
        assert_eq!(waiting.next(start + PATIENCE), Some(('c', false)));
        assert!(!waiting.answer(serial(7), true));
        assert_eq!(waiting.until(), None);
    }

    #[test]
    fn a_word_is_read_and_shown_again_after_it_was_hidden() {
        let none = || HashMap::<String, Value>::new();
        let looks = Value::from(Structure::from((
            "IBusAttrList",
            none(),
            Vec::<Value>::new(),
        )));
        let word = Value::from(Structure::from(("IBusText", none(), "gứ", looks)));
        let signal = |member: &str, body: &Message, shown: &mut String, keeps: &mut bool| {
            match super::signal(member, body, shown, keeps).unwrap() {
                Some(IbusEvent::Preedit { text, keeps }) => (text, keeps),
                other => panic!("{other:?}"),
            }
        };
        let (mut shown, mut keeps) = (String::new(), false);
        let path = "/org/freedesktop/IBus/InputContext_1";
        let made = |member: &'static str| Message::signal(path, CONTEXT, member).unwrap();
        let update = made("UpdatePreeditTextWithMode");
        let update = update.build(&(word, 2_u32, true, 1_u32)).unwrap();
        let said = signal("UpdatePreeditTextWithMode", &update, &mut shown, &mut keeps);
        assert_eq!(said, ("gứ".into(), true));
        let empty = made("HidePreeditText").build(&()).unwrap();
        let said = signal("HidePreeditText", &empty, &mut shown, &mut keeps);
        assert_eq!(said, (String::new(), true));
        let said = signal("ShowPreeditText", &empty, &mut shown, &mut keeps);
        assert_eq!(said, ("gứ".into(), true));
    }
}
