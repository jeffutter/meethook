//! The AppKit half of the menu bar app.
//!
//! One timer does all the work: it takes what the run has said, advances the clock and repaints
//! what changed. It runs in the common run loop modes, which is what keeps it going while the
//! menu is open and while a quit is waiting for a session to finalize.
//!
//! # Two rules for anything added here
//!
//! **No `RefCell` borrow across an AppKit call.** AppKit calls back synchronously (`terminate:`
//! asks the delegate before it returns), and a second borrow would panic inside an Objective-C
//! callback, which aborts the process in the middle of a recording. Decide under the borrow, let
//! it go, then call.
//!
//! **Never `terminate:` from the timer.** A quit that has to wait spins a run loop *inside*
//! `terminate:`, and a timer does not fire again inside its own callback, so the tick that would
//! end the wait would never come.

use std::cell::{Cell, OnceCell, RefCell};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use meethook_session::{
    Classification, LockState, Paths, RecordLock, WriteLock, discover_sessions,
};
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObjectProtocol, ProtocolObject, Sel};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSApplicationDelegate,
    NSApplicationTerminateReply, NSControlStateValueOff, NSControlStateValueOn, NSImage, NSMenu,
    NSMenuItem, NSStatusBar, NSStatusItem, NSVariableStatusItemLength, NSWorkspace,
};
use objc2_foundation::{
    NSActivityOptions, NSArray, NSNotification, NSObject, NSProcessInfo, NSRunLoop,
    NSRunLoopCommonModes, NSString, NSTimer, NSURL, NSUserDefaults, ns_string,
};
use objc2_service_management::{SMAppService, SMAppServiceStatus};

use super::log;
use super::model::{Icon, LoginItem, MeetingView, MenuModel, MenuView, RunEnd, TranscribeView};
use super::run::{Ended, Run};
use crate::record::Note;
use crate::transcriber::{Event as QueueEvent, JobEnd, Queue};

/// How often the menu catches up. Half a second, so the clock never visibly skips one.
const TICK_SECS: f64 = 0.5;

/// How often the pending count and the write lock are looked at while no transcription runs.
const COUNT_EVERY: Duration = Duration::from_secs(5);

/// The user-defaults key of "Transcribe Automatically".
const AUTO_TRANSCRIBE_KEY: &str = "AutoTranscribe";

/// Set by the signal handler, acted on by the tick.
static QUIT_SIGNALLED: AtomicBool = AtomicBool::new(false);

/// Runs the menu bar app until it is quit: the `menubar` command.
///
/// Must be called on the main thread. A quit exits the process from inside AppKit, so code after
/// `app.run()` does not run; whatever has to happen at a quit belongs in
/// `applicationShouldTerminate:`.
pub(crate) fn menubar(paths: Paths) -> Result<()> {
    let mtm = MainThreadMarker::new().context("the menu bar app must run on the main thread")?;

    // Ctrl-C, SIGTERM, and the SIGHUP of the terminal that launched this. They quit the way the
    // menu does, so a recording is finalized.
    ctrlc::set_handler(|| QUIT_SIGNALLED.store(true, Ordering::Relaxed))
        .context("could not install the interrupt handler")?;

    let app = NSApplication::sharedApplication(mtm);
    // A status item and no Dock icon.
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    // AppKit holds its delegate weakly; this local is what keeps it alive.
    let delegate = Delegate::new(mtm, paths);
    app.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
    app.run();
    Ok(())
}

struct Ivars {
    paths: Paths,
    state: RefCell<State>,
    /// Built once AppKit has finished launching.
    ui: OnceCell<Ui>,
    /// A quit is waiting for the run to end, and AppKit for our answer. It is answered once.
    quit_pending: Cell<bool>,
}

struct State {
    model: MenuModel,
    run: Option<(Run, AwakeToken)>,
    /// The transcription child, if one runs, and the finished recordings waiting to be
    /// transcribed automatically. Dropping it kills the child.
    queue: Queue,
    /// When sessions were last counted, so that a directory listing is not made every tick.
    counted_at: Option<Instant>,
    painted: Option<MenuView>,
}

struct Ui {
    status_item: Retained<NSStatusItem>,
    headline: Retained<NSMenuItem>,
    detail: Retained<NSMenuItem>,
    /// What to do about a missing grant.
    hint: Retained<NSMenuItem>,
    open_settings: Retained<NSMenuItem>,
    /// The latest start or finish failure.
    trouble: Retained<NSMenuItem>,
    overrun: Retained<NSMenuItem>,
    start_stop: Retained<NSMenuItem>,
    stop_recording: Retained<NSMenuItem>,
    /// Takes `stop_recording`'s place after a hand stop while the call is still up.
    resume_recording: Retained<NSMenuItem>,
    /// What is attached, a disabled label.
    meeting_line: Retained<NSMenuItem>,
    /// Opens the offers and the removal.
    meeting_menu: Retained<NSMenuItem>,
    meeting_sep: Retained<NSMenuItem>,
    /// How many sessions wait for a transcript.
    pending: Retained<NSMenuItem>,
    transcribe_progress: Retained<NSMenuItem>,
    transcribe_stalled: Retained<NSMenuItem>,
    transcribe_failure: Retained<NSMenuItem>,
    transcribe_lock: Retained<NSMenuItem>,
    transcribe: Retained<NSMenuItem>,
    cancel_transcribe: Retained<NSMenuItem>,
    auto_transcribe: Retained<NSMenuItem>,
    launch_at_login: Retained<NSMenuItem>,
    /// What was last painted on `launch_at_login`.
    login_painted: Cell<Option<LoginItem>>,
}

define_class!(
    // SAFETY: `NSObject` has no subclassing requirements, and `Delegate` does not implement
    // `Drop`.
    #[unsafe(super = NSObject)]
    #[thread_kind = MainThreadOnly]
    #[ivars = Ivars]
    struct Delegate;

    // SAFETY: `NSObjectProtocol` has no safety requirements.
    unsafe impl NSObjectProtocol for Delegate {}

    // SAFETY: the methods have the signatures `NSApplicationDelegate` gives them.
    unsafe impl NSApplicationDelegate for Delegate {
        #[unsafe(method(applicationDidFinishLaunching:))]
        fn did_finish_launching(&self, _: &NSNotification) {
            let ui = self.build_ui();
            let _ = self.ivars().ui.set(ui);
            self.paint_login_item();
            self.start_listening();
            self.start_ticking();
        }

        /// The last thing before the process exits, and the backstop for a second quit: AppKit
        /// exits at once when one arrives while the first is still waiting (observed on macOS
        /// 27.2), which would cut the session off mid-finalize. A normal quit finds no run here.
        #[unsafe(method(applicationWillTerminate:))]
        fn will_terminate(&self, _: &NSNotification) {
            let run = {
                let state = &mut *self.ivars().state.borrow_mut();
                // Killed, not waited for: a transcription loses nothing, and its files are
                // written atomically.
                state.queue.cancel();
                let must_wait = state.model.quit_must_wait();
                state.run.take().filter(|_| must_wait)
            };
            if let Some((run, _awake)) = run {
                run.stop();
                run.outcome();
            }
        }

        /// Quit, logout and shutdown all ask here first.
        #[unsafe(method(applicationShouldTerminate:))]
        fn should_terminate(&self, _: &NSApplication) -> NSApplicationTerminateReply {
            if self.ivars().quit_pending.get() {
                return NSApplicationTerminateReply::TerminateLater;
            }
            self.catch_up();
            // A transcription never holds a quit up; only the recorder does.
            self.ivars().state.borrow_mut().queue.cancel();
            let must_wait = self.ivars().state.borrow().model.quit_must_wait();
            self.stop_listening();
            if must_wait {
                self.ivars().quit_pending.set(true);
                NSApplicationTerminateReply::TerminateLater
            } else {
                NSApplicationTerminateReply::TerminateNow
            }
        }
    }

    impl Delegate {
        #[unsafe(method(tick:))]
        fn tick(&self, _: &NSTimer) {
            self.catch_up();

            let running = self.ivars().state.borrow().run.is_some();
            let app = NSApplication::sharedApplication(self.mtm());
            if self.ivars().quit_pending.get() {
                // However the run ended: a session that could not be finalized is no reason to
                // refuse to quit.
                if !running {
                    self.ivars().quit_pending.set(false);
                    app.replyToApplicationShouldTerminate(true);
                }
            } else if QUIT_SIGNALLED.swap(false, Ordering::Relaxed) {
                // Not from in here: see the module's second rule.
                // SAFETY: `quit:` is defined below and ignores its argument.
                unsafe {
                    let _: () = msg_send![
                        self,
                        performSelector: sel!(quit:),
                        withObject: std::ptr::null::<AnyObject>(),
                        afterDelay: 0.0_f64,
                        inModes: &*NSArray::from_slice(&[NSRunLoopCommonModes]),
                    ];
                }
            }
        }

        #[unsafe(method(startOrStop:))]
        fn start_or_stop(&self, _: Option<&AnyObject>) {
            let running = self.ivars().state.borrow().run.is_some();
            if running {
                self.stop_listening();
            } else {
                self.start_listening();
            }
        }

        #[unsafe(method(stopRecording:))]
        fn stop_recording(&self, _: Option<&AnyObject>) {
            if let Some((run, _)) = &self.ivars().state.borrow().run {
                run.stop_recording();
            }
        }

        #[unsafe(method(resumeRecording:))]
        fn resume_recording(&self, _: Option<&AnyObject>) {
            if let Some((run, _)) = &self.ivars().state.borrow().run {
                run.resume_recording();
            }
        }

        #[unsafe(method(pickMeeting:))]
        fn pick_meeting(&self, sender: &NSMenuItem) {
            // Decide under the borrow, then let it go before calling out.
            let event_id = {
                let state = self.ivars().state.borrow();
                usize::try_from(sender.tag()).ok().and_then(|index| {
                    let painted = state.painted.as_ref()?;
                    Some(painted.meeting.offers.get(index)?.event_id.clone())
                })
            };
            // The menu changes when the run confirms the pick, not on the click.
            if let (Some(event_id), Some((run, _))) =
                (event_id, &self.ivars().state.borrow().run)
            {
                run.pick_meeting(event_id);
            }
        }

        #[unsafe(method(clearMeeting:))]
        fn clear_meeting(&self, _: Option<&AnyObject>) {
            if let Some((run, _)) = &self.ivars().state.borrow().run {
                run.clear_meeting();
            }
        }

        #[unsafe(method(startTranscribe:))]
        fn start_transcribe(&self, _: Option<&AnyObject>) {
            self.start_transcribing();
        }

        #[unsafe(method(cancelTranscribe:))]
        fn cancel_transcribe(&self, _: Option<&AnyObject>) {
            {
                let State { model, queue, .. } = &mut *self.ivars().state.borrow_mut();
                // Cancel means stop transcribing, not move on to the next one.
                if queue.cancel() {
                    model.transcribe_cancelling();
                }
            }
            self.paint();
        }

        #[unsafe(method(toggleAutoTranscribe:))]
        fn toggle_auto_transcribe(&self, _: Option<&AnyObject>) {
            let auto = {
                let state = &mut *self.ivars().state.borrow_mut();
                let auto = !state.model.auto_transcribe();
                state.model.set_auto_transcribe(auto);
                if !auto {
                    state.queue.forget_waiting();
                }
                auto
            };
            NSUserDefaults::standardUserDefaults()
                .setBool_forKey(auto, &NSString::from_str(AUTO_TRANSCRIBE_KEY));
            self.paint();
        }

        #[unsafe(method(openSettings:))]
        fn open_settings(&self, _: Option<&AnyObject>) {
            // Decide under the borrow, then let it go before calling out.
            let pane = self
                .ivars()
                .state
                .borrow()
                .painted
                .as_ref()
                .and_then(|view| view.settings_pane);
            if let Some(pane) = pane {
                open_url(NSURL::URLWithString(&NSString::from_str(pane.url())));
            }
        }

        #[unsafe(method(openLog:))]
        fn open_log(&self, _: Option<&AnyObject>) {
            if let Some(path) = log::ensure() {
                open_url(Some(NSURL::fileURLWithPath(&NSString::from_str(
                    &path.to_string_lossy(),
                ))));
            }
        }

        #[unsafe(method(toggleLaunchAtLogin:))]
        fn toggle_launch_at_login(&self, _: Option<&AnyObject>) {
            // SAFETY: plain message sends to the main-app service object.
            unsafe {
                let service = SMAppService::mainAppService();
                match login_item() {
                    LoginItem::NeedsApproval => SMAppService::openSystemSettingsLoginItems(),
                    LoginItem::Unavailable => {}
                    LoginItem::On => {
                        if let Err(e) = service.unregisterAndReturnError() {
                            log::append(&format!("Launch at Login: could not turn off: {e}"));
                        }
                    }
                    LoginItem::Off => {
                        if let Err(e) = service.registerAndReturnError() {
                            log::append(&format!("Launch at Login: could not turn on: {e}"));
                        }
                    }
                }
            }
            self.paint_login_item();
        }

        #[unsafe(method(quit:))]
        fn quit(&self, _: Option<&AnyObject>) {
            // A signal and a click can both ask; one wait is enough.
            if !self.ivars().quit_pending.get() {
                NSApplication::sharedApplication(self.mtm()).terminate(None);
            }
        }
    }
);

impl Delegate {
    fn new(mtm: MainThreadMarker, paths: Paths) -> Retained<Self> {
        let mut model = MenuModel::new();
        let queue = Queue::new(paths.clone(), || {
            log::child_stderr().map_or_else(Stdio::null, Stdio::from)
        });
        model.set_auto_transcribe(
            NSUserDefaults::standardUserDefaults()
                .boolForKey(&NSString::from_str(AUTO_TRANSCRIBE_KEY)),
        );
        let this = Self::alloc(mtm).set_ivars(Ivars {
            paths,
            state: RefCell::new(State {
                model,
                run: None,
                queue,
                counted_at: None,
                painted: None,
            }),
            ui: OnceCell::new(),
            quit_pending: Cell::new(false),
        });
        // SAFETY: `NSObject`'s `init` takes nothing and returns the object.
        unsafe { msg_send![super(this), init] }
    }

    fn start_listening(&self) {
        {
            let state = &mut *self.ivars().state.borrow_mut();
            if state.run.is_some() {
                return;
            }
            match Run::start(self.ivars().paths.clone()) {
                Ok(run) => {
                    state.run = Some((run, AwakeToken::take()));
                    state.model.run_started();
                }
                Err(e) => {
                    let end = RunEnd::Failed(format!("Could not start the recorder: {e}"));
                    log_end(&end);
                    state.model.run_ended(end);
                }
            }
        }
        self.paint();
    }

    fn stop_listening(&self) {
        {
            let state = &mut *self.ivars().state.borrow_mut();
            if let Some((run, _)) = &state.run {
                run.stop();
                state.model.stop_requested();
            }
        }
        self.paint();
    }

    /// Transcribe Now: every session that waits, the queued ones included.
    fn start_transcribing(&self) {
        {
            let State {
                model,
                queue,
                counted_at,
                ..
            } = &mut *self.ivars().state.borrow_mut();
            if queue.running() {
                return;
            }
            // Asked again here rather than trusting the last look: it may be seconds old.
            if let LockState::Held(holder) = WriteLock::probe(&self.ivars().paths) {
                model.transcribe_lock_held(holder.pid);
            } else {
                model.transcribe_lock_free();
                queue.start_all(|event| show_transcribe_event(model, counted_at, event));
            }
        }
        self.paint();
    }

    /// Brings the model up to date with the run and the world, and the menu with the model.
    fn catch_up(&self) {
        {
            let State {
                model, run, queue, ..
            } = &mut *self.ivars().state.borrow_mut();
            // Nothing new starts once a quit is under way: it waits only for the recorder.
            let queueing = model.auto_transcribe() && !self.ivars().quit_pending.get();
            let now = Instant::now();
            let ended = loop {
                match run.as_ref().map(|(run, _)| run.poll()) {
                    Some(Ok(Some(note))) => {
                        if let Some(line) = log::note_line(&note) {
                            log::append(&line);
                        }
                        model.note(&note, now);
                        if let Note::Recorded { id, .. } = note
                            && queueing
                        {
                            queue.add(id);
                        }
                    }
                    Some(Err(Ended)) => break run.take(),
                    Some(Ok(None)) | None => break None,
                }
            };
            if let Some((run, _awake)) = ended {
                let end = run.outcome();
                log_end(&end);
                model.run_ended(end);
            }
            // Asked only while the menu is naming another recorder, and never taking the lock.
            if model.lock_is_taken() && RecordLock::probe(&self.ivars().paths) == LockState::Free {
                model.lock_free();
            }
        }
        {
            let State {
                model,
                queue,
                counted_at,
                ..
            } = &mut *self.ivars().state.borrow_mut();
            catch_up_transcribe(&self.ivars().paths, model, queue, counted_at);
        }
        self.paint();
        // Read from the system every tick: System Settings can change it behind our back.
        self.paint_login_item();
    }

    /// Shows the system's login-item state on its menu item, if that changed.
    fn paint_login_item(&self) {
        let Some(ui) = self.ivars().ui.get() else {
            return;
        };
        let mut painted = ui.login_painted.get();
        let to_paint = LoginItem::to_paint(&mut painted, login_item());
        ui.login_painted.set(painted);
        let Some(now) = to_paint else {
            return;
        };
        ui.launch_at_login
            .setTitle(&NSString::from_str(now.title()));
        ui.launch_at_login.setEnabled(now.enabled());
        ui.launch_at_login.setState(if now.checked() {
            NSControlStateValueOn
        } else {
            NSControlStateValueOff
        });
    }

    /// Puts the model on screen, if it would look any different.
    fn paint(&self) {
        let Some(ui) = self.ivars().ui.get() else {
            return;
        };
        let (view, icon_changed, meeting_changed) = {
            let state = &mut *self.ivars().state.borrow_mut();
            let view = state.model.view(Instant::now());
            let before = state.painted.replace(view.clone());
            if before.as_ref() == Some(&view) {
                return;
            }
            let meeting_changed = before.as_ref().map(|b| &b.meeting) != Some(&view.meeting);
            (
                view.clone(),
                before.map(|b| b.icon) != Some(view.icon),
                meeting_changed,
            )
        };

        ui.headline.setTitle(&NSString::from_str(&view.headline));
        ui.detail.setHidden(view.detail.is_none());
        ui.detail
            .setTitle(&NSString::from_str(view.detail.as_deref().unwrap_or("")));
        for (item, text) in [
            (&ui.hint, view.hint.as_deref()),
            (&ui.trouble, view.trouble.as_deref()),
            (&ui.overrun, view.overrun.as_deref()),
        ] {
            item.setHidden(text.is_none());
            item.setTitle(&NSString::from_str(text.unwrap_or("")));
        }
        ui.open_settings.setHidden(view.settings_pane.is_none());
        ui.start_stop
            .setTitle(&NSString::from_str(view.start_stop.label()));
        ui.start_stop.setEnabled(view.start_stop_enabled);
        paint_transcribe(ui, &view.transcribe);
        ui.stop_recording.setEnabled(view.stop_recording_enabled);
        ui.stop_recording.setHidden(!view.stop_recording_enabled);
        ui.resume_recording
            .setEnabled(view.resume_recording_enabled);
        ui.resume_recording
            .setHidden(!view.resume_recording_enabled);
        if meeting_changed {
            self.paint_meeting(ui, &view.meeting);
        }
        if icon_changed {
            self.paint_icon(ui, view.icon);
        }
    }

    /// Rebuilds the meeting section. Only called when it changed, so an open menu is not
    /// rebuilt under the pointer by the clock's ticks.
    fn paint_meeting(&self, ui: &Ui, meeting: &MeetingView) {
        let shown = meeting.current.is_some();
        ui.meeting_line.setHidden(!shown);
        ui.meeting_menu.setHidden(!shown);
        ui.meeting_sep.setHidden(!shown);
        ui.meeting_line.setTitle(&NSString::from_str(
            meeting.current.as_deref().unwrap_or(""),
        ));
        let submenu = NSMenu::new(self.mtm());
        submenu.setAutoenablesItems(false);
        for (index, offer) in meeting.offers.iter().enumerate() {
            let item = self.item(&offer.title, Some(sel!(pickMeeting:)), "");
            item.setTag(index as isize);
            item.setState(if offer.checked {
                NSControlStateValueOn
            } else {
                NSControlStateValueOff
            });
            submenu.addItem(&item);
        }
        if let Some(note) = &meeting.empty_note {
            let item = self.item(note, None, "");
            item.setEnabled(false);
            submenu.addItem(&item);
        }
        submenu.addItem(&NSMenuItem::separatorItem(self.mtm()));
        let remove = self.item("Remove Meeting", Some(sel!(clearMeeting:)), "");
        remove.setEnabled(meeting.can_remove);
        submenu.addItem(&remove);
        ui.meeting_menu.setSubmenu(Some(&submenu));
    }

    fn paint_icon(&self, ui: &Ui, icon: Icon) {
        let Some(button) = ui.status_item.button(self.mtm()) else {
            return;
        };
        let (symbol, description) = match icon {
            Icon::Off => ("mic.slash", "meethook, off"),
            Icon::Listening => ("mic", "meethook, listening"),
            Icon::Recording => ("record.circle.fill", "meethook, recording"),
            Icon::Busy => ("hourglass", "meethook, busy"),
        };
        let image = NSImage::imageWithSystemSymbolName_accessibilityDescription(
            &NSString::from_str(symbol),
            Some(&NSString::from_str(description)),
        );
        // Words are the fallback for a symbol this macOS lacks: an item with neither would be
        // invisible, and there would be no way to quit.
        let title = if image.is_some() { "" } else { description };
        if let Some(image) = &image {
            image.setTemplate(true);
        }
        button.setImage(image.as_deref());
        button.setTitle(&NSString::from_str(title));
    }

    fn build_ui(&self) -> Ui {
        let mtm = self.mtm();
        let menu = NSMenu::new(mtm);
        // The model decides what is enabled, not the responder chain.
        menu.setAutoenablesItems(false);

        let label = || {
            let item = self.item("", None, "");
            item.setEnabled(false);
            item
        };
        let ui = Ui {
            status_item: NSStatusBar::systemStatusBar()
                .statusItemWithLength(NSVariableStatusItemLength),
            headline: label(),
            detail: label(),
            hint: label(),
            open_settings: self.item("Open System Settings...", Some(sel!(openSettings:)), ""),
            trouble: label(),
            overrun: label(),
            start_stop: self.item("", Some(sel!(startOrStop:)), ""),
            stop_recording: self.item("Stop This Recording", Some(sel!(stopRecording:)), ""),
            resume_recording: self.item("Resume Recording", Some(sel!(resumeRecording:)), ""),
            meeting_line: label(),
            meeting_menu: self.item("Change Meeting", None, ""),
            meeting_sep: NSMenuItem::separatorItem(mtm),
            pending: label(),
            transcribe_progress: label(),
            transcribe_stalled: label(),
            transcribe_failure: label(),
            transcribe_lock: label(),
            transcribe: self.item("", Some(sel!(startTranscribe:)), ""),
            cancel_transcribe: self.item("Cancel Transcription", Some(sel!(cancelTranscribe:)), ""),
            launch_at_login: self.item("Launch at Login", Some(sel!(toggleLaunchAtLogin:)), ""),
            login_painted: Cell::new(None),
            auto_transcribe: self.item(
                "Transcribe Automatically",
                Some(sel!(toggleAutoTranscribe:)),
                "",
            ),
        };
        for item in [
            &ui.meeting_line,
            &ui.meeting_menu,
            &ui.meeting_sep,
            &ui.detail,
            &ui.hint,
            &ui.open_settings,
            &ui.trouble,
            &ui.overrun,
            &ui.transcribe_progress,
            &ui.transcribe_stalled,
            &ui.transcribe_failure,
            &ui.transcribe_lock,
            &ui.cancel_transcribe,
        ] {
            item.setHidden(true);
        }
        let open_log = self.item("Open Log", Some(sel!(openLog:)), "");
        let quit = self.item("Quit meethook", Some(sel!(quit:)), "q");

        menu.addItem(&ui.headline);
        menu.addItem(&ui.detail);
        menu.addItem(&ui.hint);
        menu.addItem(&ui.open_settings);
        menu.addItem(&ui.trouble);
        menu.addItem(&ui.overrun);
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        menu.addItem(&ui.start_stop);
        menu.addItem(&ui.stop_recording);
        menu.addItem(&ui.resume_recording);
        menu.addItem(&ui.meeting_sep);
        menu.addItem(&ui.meeting_line);
        menu.addItem(&ui.meeting_menu);
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        menu.addItem(&ui.pending);
        menu.addItem(&ui.transcribe_progress);
        menu.addItem(&ui.transcribe_stalled);
        menu.addItem(&ui.transcribe_failure);
        menu.addItem(&ui.transcribe_lock);
        menu.addItem(&ui.transcribe);
        menu.addItem(&ui.cancel_transcribe);
        menu.addItem(&ui.auto_transcribe);
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        menu.addItem(&ui.launch_at_login);
        menu.addItem(&open_log);
        menu.addItem(&quit);
        ui.status_item.setMenu(Some(&menu));
        ui
    }

    fn item(&self, title: &str, action: Option<Sel>, key: &str) -> Retained<NSMenuItem> {
        // SAFETY: every action passed here is defined on this class and takes the one argument
        // an action takes. The menu holds its target weakly, and the delegate outlives it.
        unsafe {
            let item = NSMenuItem::initWithTitle_action_keyEquivalent(
                NSMenuItem::alloc(self.mtm()),
                &NSString::from_str(title),
                action,
                &NSString::from_str(key),
            );
            item.setTarget(Some(self));
            item
        }
    }

    fn start_ticking(&self) {
        // SAFETY: `tick:` is defined on this class and takes the timer. The timer lives as long
        // as the process, and so does the delegate it retains.
        unsafe {
            let timer = NSTimer::timerWithTimeInterval_target_selector_userInfo_repeats(
                TICK_SECS,
                self,
                sel!(tick:),
                None,
                true,
            );
            NSRunLoop::currentRunLoop().addTimer_forMode(&timer, NSRunLoopCommonModes);
        }
    }
}

/// Tells the model what the transcription queue did.
fn show_transcribe_event(
    model: &mut MenuModel,
    counted_at: &mut Option<Instant>,
    event: QueueEvent,
) {
    match event {
        QueueEvent::Progress(at, progress) => {
            model.transcribe_event(&progress, at);
            return;
        }
        QueueEvent::Started(_) => model.transcribe_started(Instant::now()),
        QueueEvent::Ended(_, end) => {
            log_transcribe_end(&end);
            model.transcribe_ended(end);
        }
        // The lock note says why.
        QueueEvent::Waiting => {}
    }
    // The pending count or the lock has changed: look again on this tick, not in 5 seconds.
    *counted_at = None;
}

/// Counts the sessions that wait for a transcript: those with a `session.json` and no
/// `transcript.json`. A session still being recorded has no `session.json` yet.
fn count_pending(paths: &Paths) -> usize {
    discover_sessions(paths).map_or(0, |sessions| {
        sessions
            .iter()
            .filter(|s| s.classification == Classification::Valid)
            .count()
    })
}

/// The transcription half of a tick: steps the queue, and while no child runs, looks at the
/// pending count and the write lock now and then.
fn catch_up_transcribe(
    paths: &Paths,
    model: &mut MenuModel,
    queue: &mut Queue,
    counted_at: &mut Option<Instant>,
) {
    queue.step(|event| show_transcribe_event(model, counted_at, event));
    if !queue.running() {
        let now = Instant::now();
        if counted_at.is_none_or(|at| now.duration_since(at) >= COUNT_EVERY) {
            model.pending_counted(count_pending(paths));
            match WriteLock::probe(paths) {
                LockState::Held(holder) => model.transcribe_lock_held(holder.pid),
                LockState::Free | LockState::Unknown => model.transcribe_lock_free(),
            }
            *counted_at = Some(now);
        }
    }
}

fn log_transcribe_end(end: &JobEnd) {
    if let Some(line) = log::transcribe_end_line(end) {
        log::append(&line);
    }
}

/// The system's view of this app as a login item. Outside an installed .app the service reports
/// not found, which is shown as unavailable rather than as an error.
fn login_item() -> LoginItem {
    // SAFETY: a plain message send to the main-app service object.
    let status = unsafe { SMAppService::mainAppService().status() };
    if status == SMAppServiceStatus::Enabled {
        LoginItem::On
    } else if status == SMAppServiceStatus::RequiresApproval {
        LoginItem::NeedsApproval
    } else if status == SMAppServiceStatus::NotRegistered {
        LoginItem::Off
    } else {
        LoginItem::Unavailable
    }
}

fn paint_transcribe(ui: &Ui, view: &TranscribeView) {
    ui.pending.setTitle(&NSString::from_str(&view.pending_line));
    for (item, text) in [
        (&ui.transcribe_progress, view.progress_line.as_deref()),
        (&ui.transcribe_stalled, view.stalled_line.as_deref()),
        (&ui.transcribe_failure, view.failure_line.as_deref()),
        (&ui.transcribe_lock, view.lock_note.as_deref()),
    ] {
        item.setHidden(text.is_none());
        item.setTitle(&NSString::from_str(text.unwrap_or("")));
    }
    ui.transcribe
        .setTitle(&NSString::from_str(view.action.label()));
    ui.transcribe.setEnabled(view.action_enabled);
    ui.cancel_transcribe.setHidden(!view.running);
    ui.cancel_transcribe.setEnabled(view.cancel_enabled);
    ui.auto_transcribe.setState(if view.auto {
        NSControlStateValueOn
    } else {
        NSControlStateValueOff
    });
}

/// Writes how a run ended to the log, if it ended in anything worth saying.
fn log_end(end: &RunEnd) {
    if let Some(line) = log::end_line(end) {
        log::append(&line);
    }
}

/// Hands a URL to the system: a Settings pane, or the log file in whatever opens it.
fn open_url(url: Option<Retained<NSURL>>) {
    if let Some(url) = url {
        NSWorkspace::sharedWorkspace().openURL(&url);
    }
}

/// Keeps App Nap off this process for as long as it lives, without keeping the Mac awake.
struct AwakeToken(Retained<ProtocolObject<dyn NSObjectProtocol>>);

impl AwakeToken {
    fn take() -> Self {
        AwakeToken(
            NSProcessInfo::processInfo().beginActivityWithOptions_reason(
                NSActivityOptions::UserInitiatedAllowingIdleSystemSleep,
                ns_string!("Listening for calls"),
            ),
        )
    }
}

impl Drop for AwakeToken {
    fn drop(&mut self) {
        // SAFETY: the token came from `beginActivityWithOptions:reason:`, and ends once.
        unsafe { NSProcessInfo::processInfo().endActivity(&self.0) };
    }
}
