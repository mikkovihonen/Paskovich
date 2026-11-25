use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, Bool, Imp, NSObject, NSObjectProtocol, ProtocolObject, Sel};
use objc2::{MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
#[allow(deprecated)]
use objc2_app_kit::NSFilenamesPboardType;
use objc2_app_kit::{
    NSApplication, NSDragOperation, NSDraggingContext, NSDraggingInfo, NSDraggingItem,
    NSDraggingSession, NSDraggingSource, NSEvent, NSPasteboard, NSPasteboardTypeFileURL,
    NSPasteboardWriting, NSView, NSWorkspace,
};
use objc2_foundation::{NSArray, NSPoint, NSRect, NSSize, NSString, NSURL};

use crate::DragError;
use crate::cache::is_supported_audio_path;

static OUTBOUND_DRAG_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Returns `true` while an outbound MIDI `NSDraggingSession` initiated by `GrooveBlueprint`
/// is active so the plugin's own `NSView` suppresses audio-file drop ingestion.
#[must_use]
pub fn is_outbound_drag_active() -> bool {
    OUTBOUND_DRAG_ACTIVE.load(Ordering::Acquire)
}

/// Pure helper evaluating whether an incoming file drop should be accepted on the plugin `NSView`.
#[must_use]
pub fn should_accept_dropped_audio_path(path: &Path) -> bool {
    !is_outbound_drag_active() && is_supported_audio_path(path)
}

/// Test/diagnostic hook to simulate an active outbound MIDI drag session cleanly.
pub fn set_outbound_drag_active_for_test(active: bool) {
    OUTBOUND_DRAG_ACTIVE.store(active, Ordering::Release);
}

#[derive(Clone)]
struct DropTargetEntry {
    dropped_audio: Arc<Mutex<Option<PathBuf>>>,
    hovering_audio: Arc<AtomicBool>,
}

fn registry() -> &'static Mutex<BTreeMap<usize, DropTargetEntry>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<usize, DropTargetEntry>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = ()]
    struct GrooveDraggingSource;

    unsafe impl NSObjectProtocol for GrooveDraggingSource {}

    unsafe impl NSDraggingSource for GrooveDraggingSource {
        #[unsafe(method(draggingSession:sourceOperationMaskForDraggingContext:))]
        fn dragging_session_source_operation_mask(
            &self,
            _session: &NSDraggingSession,
            context: NSDraggingContext,
        ) -> NSDragOperation {
            let _ = context;
            NSDragOperation::Copy
        }

        #[unsafe(method(draggingSession:willBeginAtPoint:))]
        fn dragging_session_will_begin_at_point(
            &self,
            _session: &NSDraggingSession,
            _screen_point: NSPoint,
        ) {
            OUTBOUND_DRAG_ACTIVE.store(true, Ordering::Release);
        }

        #[unsafe(method(draggingSession:endedAtPoint:operation:))]
        fn dragging_session_ended_at_point_operation(
            &self,
            _session: &NSDraggingSession,
            _screen_point: NSPoint,
            _operation: NSDragOperation,
        ) {
            OUTBOUND_DRAG_ACTIVE.store(false, Ordering::Release);
        }
    }
);

impl GrooveDraggingSource {
    fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this = mtm.alloc::<Self>().set_ivars(());
        unsafe { msg_send![super(this), init] }
    }
}

/// Active drop-handler registration handle bound to the opened plugin `NSView`.
#[derive(Debug)]
pub struct InstalledDropGuard {
    target_view_addr: usize,
}

impl Drop for InstalledDropGuard {
    fn drop(&mut self) {
        if self.target_view_addr != 0
            && let Ok(mut reg) = registry().lock()
        {
            reg.remove(&self.target_view_addr);
        }
        OUTBOUND_DRAG_ACTIVE.store(false, Ordering::Release);
    }
}

fn resolve_target_nsview(parent_nsview: *mut c_void) -> Option<Retained<NSView>> {
    if parent_nsview.is_null() {
        return None;
    }
    let parent_ref: &NSView = unsafe { &*parent_nsview.cast::<NSView>() };
    let subviews = parent_ref.subviews();
    if let Some(last) = subviews.lastObject() {
        Some(last)
    } else {
        let retained: Retained<NSView> = unsafe { Retained::retain(parent_nsview.cast::<NSView>())? };
        Some(retained)
    }
}

fn extract_audio_path_from_dragging_info(
    sender: Option<&ProtocolObject<dyn NSDraggingInfo>>,
) -> Option<PathBuf> {
    let sender = sender?;
    let pasteboard: Retained<NSPasteboard> = sender.draggingPasteboard();

    #[allow(deprecated)]
    if let Some(plist) = pasteboard.propertyListForType(unsafe { NSFilenamesPboardType })
        && let Ok(arr) = plist.downcast::<NSArray>()
    {
        for item in &arr {
            if let Ok(ns_str) = item.downcast::<NSString>() {
                let candidate = PathBuf::from(ns_str.to_string());
                if is_supported_audio_path(&candidate) {
                    return Some(candidate);
                }
            }
        }
    }

    let url_type_str = pasteboard.stringForType(unsafe { NSPasteboardTypeFileURL });
    if let Some(url_str) = url_type_str
        && let Some(url) = NSURL::URLWithString(&url_str)
        && let Some(path) = url.path()
    {
        let candidate = PathBuf::from(path.to_string());
        if is_supported_audio_path(&candidate) {
            return Some(candidate);
        }
    }

    None
}

fn entry_for_view(this: &NSView) -> Option<DropTargetEntry> {
    let addr = std::ptr::from_ref(this) as usize;
    registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&addr)
        .cloned()
}

extern "C-unwind" fn hooked_dragging_entered(
    this: &NSView,
    _sel: Sel,
    sender: Option<&ProtocolObject<dyn NSDraggingInfo>>,
) -> NSDragOperation {
    if is_outbound_drag_active() {
        if let Some(entry) = entry_for_view(this) {
            entry.hovering_audio.store(false, Ordering::Release);
        }
        return NSDragOperation::None;
    }
    if let Some(path) = extract_audio_path_from_dragging_info(sender)
        && should_accept_dropped_audio_path(&path)
    {
        if let Some(entry) = entry_for_view(this) {
            entry.hovering_audio.store(true, Ordering::Release);
        }
        return NSDragOperation::Copy;
    }
    NSDragOperation::None
}

extern "C-unwind" fn hooked_dragging_updated(
    this: &NSView,
    _sel: Sel,
    sender: Option<&ProtocolObject<dyn NSDraggingInfo>>,
) -> NSDragOperation {
    if is_outbound_drag_active() {
        if let Some(entry) = entry_for_view(this) {
            entry.hovering_audio.store(false, Ordering::Release);
        }
        return NSDragOperation::None;
    }
    if let Some(path) = extract_audio_path_from_dragging_info(sender)
        && should_accept_dropped_audio_path(&path)
    {
        if let Some(entry) = entry_for_view(this) {
            entry.hovering_audio.store(true, Ordering::Release);
        }
        return NSDragOperation::Copy;
    }
    NSDragOperation::None
}

extern "C-unwind" fn hooked_dragging_exited(
    this: &NSView,
    _sel: Sel,
    _sender: Option<&ProtocolObject<dyn NSDraggingInfo>>,
) {
    if let Some(entry) = entry_for_view(this) {
        entry.hovering_audio.store(false, Ordering::Release);
    }
}

extern "C-unwind" fn hooked_perform_drag_operation(
    this: &NSView,
    _sel: Sel,
    sender: Option<&ProtocolObject<dyn NSDraggingInfo>>,
) -> Bool {
    if is_outbound_drag_active() {
        return Bool::NO;
    }
    let Some(entry) = entry_for_view(this) else {
        return Bool::NO;
    };
    entry.hovering_audio.store(false, Ordering::Release);
    let Some(path) = extract_audio_path_from_dragging_info(sender) else {
        return Bool::NO;
    };
    if !should_accept_dropped_audio_path(&path) {
        return Bool::NO;
    }
    if let Ok(mut guard) = entry.dropped_audio.lock() {
        *guard = Some(path);
    }
    Bool::YES
}

fn replace_method(cls: &AnyClass, sel: Sel, new_imp: Imp) {
    if let Some(method) = cls.instance_method(sel) {
        unsafe {
            let _ = method.set_implementation(new_imp);
        }
    }
}

/// Attach self-drop suppression + audio-file drop reception onto the child `BaseviewNSView`
/// hosted inside `parent_nsview`.
#[must_use]
pub fn install_audio_drop_handler(
    parent_nsview: *mut c_void,
    dropped_audio: Arc<Mutex<Option<PathBuf>>>,
    hovering_audio: Arc<AtomicBool>,
) -> Option<InstalledDropGuard> {
    let _mtm = MainThreadMarker::new()?;
    let target_view = resolve_target_nsview(parent_nsview)?;
    let addr = Retained::as_ptr(&target_view) as usize;

    // Register modern file URL type alongside legacy NSFilenamesPboardType on this view.
    #[allow(deprecated)]
    let types = NSArray::from_slice(&[
        unsafe { NSPasteboardTypeFileURL },
        unsafe { NSFilenamesPboardType },
    ]);
    target_view.registerForDraggedTypes(&types);

    // Only override dragging methods on dynamic BaseviewNSView_* subclasses, never on host system classes.
    let cls: &AnyClass = objc2::runtime::AnyObject::class(target_view.as_ref());
    if cls.name().to_str().is_ok_and(|n| n.starts_with("BaseviewNSView")) {
        unsafe {
            replace_method(
                cls,
                sel!(draggingEntered:),
                std::mem::transmute::<
                    extern "C-unwind" fn(&NSView, Sel, Option<&ProtocolObject<dyn NSDraggingInfo>>) -> NSDragOperation,
                    Imp,
                >(hooked_dragging_entered),
            );
            replace_method(
                cls,
                sel!(draggingUpdated:),
                std::mem::transmute::<
                    extern "C-unwind" fn(&NSView, Sel, Option<&ProtocolObject<dyn NSDraggingInfo>>) -> NSDragOperation,
                    Imp,
                >(hooked_dragging_updated),
            );
            replace_method(
                cls,
                sel!(draggingExited:),
                std::mem::transmute::<
                    extern "C-unwind" fn(&NSView, Sel, Option<&ProtocolObject<dyn NSDraggingInfo>>),
                    Imp,
                >(hooked_dragging_exited),
            );
            replace_method(
                cls,
                sel!(performDragOperation:),
                std::mem::transmute::<
                    extern "C-unwind" fn(&NSView, Sel, Option<&ProtocolObject<dyn NSDraggingInfo>>) -> Bool,
                    Imp,
                >(hooked_perform_drag_operation),
            );
        }
    }

    registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(
            addr,
            DropTargetEntry {
                dropped_audio,
                hovering_audio,
            },
        );

    Some(InstalledDropGuard {
        target_view_addr: addr,
    })
}

/// Start an authentic macOS `NSDraggingSession` carrying a real `file://` `NSURL`
/// pointing to a pre-materialized `.mid` file (compatible with Live, Logic, Reaper, Finder).
///
/// # Errors
/// Returns [`DragError`] if not running on the `AppKit` main thread, if the file is missing,
/// or if no active `NSEvent` / `NSView` is available for the drag gesture.
pub fn begin_midi_file_drag(parent_nsview: *mut c_void, mid_path: &Path) -> Result<(), DragError> {
    if !mid_path.is_file() {
        return Err(DragError::MissingMidiFile(mid_path.display().to_string()));
    }
    let mtm = MainThreadMarker::new().ok_or(DragError::NotMainThread)?;
    let app = NSApplication::sharedApplication(mtm);
    let event: Retained<NSEvent> = app.currentEvent().ok_or(DragError::NoCurrentEvent)?;

    let target_view = resolve_target_nsview(parent_nsview)
        .or_else(|| event.window(mtm).and_then(|w| w.contentView()))
        .ok_or(DragError::NoTargetView)?;

    let path_str = mid_path.to_str().ok_or(DragError::InvalidUtf8Path)?;
    let ns_path = NSString::from_str(path_str);
    let file_url = NSURL::fileURLWithPath(&ns_path);
    let pasteboard_writer: &ProtocolObject<dyn NSPasteboardWriting> =
        ProtocolObject::from_ref(&*file_url);

    let dragging_item =
        NSDraggingItem::initWithPasteboardWriter(mtm.alloc::<NSDraggingItem>(), pasteboard_writer);

    let win_loc = event.locationInWindow();
    let local_pt = target_view.convertPoint_fromView(win_loc, None);
    let icon = NSWorkspace::sharedWorkspace().iconForFile(&ns_path);
    let frame = NSRect::new(
        NSPoint::new(local_pt.x - 20.0, local_pt.y - 20.0),
        NSSize::new(40.0, 40.0),
    );
    unsafe {
        let icon_obj: &objc2::runtime::AnyObject = &*Retained::as_ptr(&icon).cast();
        dragging_item.setDraggingFrame_contents(frame, Some(icon_obj));
    }

    let items = NSArray::from_slice(&[&*dragging_item]);
    let source = GrooveDraggingSource::new(mtm);
    let source_proto: &ProtocolObject<dyn NSDraggingSource> = ProtocolObject::from_ref(&*source);

    OUTBOUND_DRAG_ACTIVE.store(true, Ordering::Release);
    let session = target_view.beginDraggingSessionWithItems_event_source(
        &items,
        &event,
        source_proto,
    );
    session.setAnimatesToStartingPositionsOnCancelOrFail(true);

    Ok(())
}
