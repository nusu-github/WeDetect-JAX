//! Raw C ABI bindings for the `OpenXLA` PJRT C API (`pjrt_c_api.h`, v0.x).
//!
//! All structs use `#[repr(C)]` and compute their `*_STRUCT_SIZE` constants via
//! `offset_of!(T, last_field) + size_of::<LastField>()` to match `OpenXLA`'s
//! `PJRT_STRUCT_SIZE` macro exactly (excluding trailing alignment padding).
//!
//! Adheres to `J-FFI-BOUNDARY`: this module contains only raw C ABI definitions
//! and layout invariants with zero domain or numerical logic.

#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    clippy::upper_case_acronyms,
    clippy::enum_variant_names
)]

use std::ffi::{c_char, c_int, c_void};
use std::mem::{align_of, offset_of, size_of};

/// Computes the `OpenXLA` `PJRT_STRUCT_SIZE(type, last_field)` byte count.
macro_rules! pjrt_struct_size {
    ($ty:ty, $last_field:ident, $field_ty:ty) => {
        offset_of!($ty, $last_field) + size_of::<$field_ty>()
    };
}

// -------------------------------- Opaque Handles -----------------------------

#[repr(C)]
pub(crate) struct PJRT_Extension_Base {
    pub struct_size: usize,
    pub extension_type: c_int,
    pub next: *mut PJRT_Extension_Base,
}

#[repr(C)]
pub(crate) struct PJRT_Error {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct PJRT_Event {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct PJRT_Client {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct PJRT_Device {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct PJRT_DeviceDescription {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct PJRT_Memory {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct PJRT_Executable {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct PJRT_Buffer {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_MemoryLayout {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct PJRT_ExecuteContext {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct PJRT_SendCallbackInfo {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct PJRT_RecvCallbackInfo {
    _private: [u8; 0],
}

// ---------------------------------- Version ----------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct PJRT_Api_Version {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub major_version: c_int,
    pub minor_version: c_int,
}

// ----------------------------------- Enums -----------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PJRT_Error_Code {
    OK = 0,
    CANCELLED = 1,
    UNKNOWN = 2,
    INVALID_ARGUMENT = 3,
    DEADLINE_EXCEEDED = 4,
    NOT_FOUND = 5,
    ALREADY_EXISTS = 6,
    PERMISSION_DENIED = 7,
    RESOURCE_EXHAUSTED = 8,
    FAILED_PRECONDITION = 9,
    ABORTED = 10,
    OUT_OF_RANGE = 11,
    UNIMPLEMENTED = 12,
    INTERNAL = 13,
    UNAVAILABLE = 14,
    DATA_LOSS = 15,
    UNAUTHENTICATED = 16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PJRT_NamedValue_Type {
    kString = 0,
    kInt64 = 1,
    kInt64List = 2,
    kFloat = 3,
    kBool = 4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PJRT_Buffer_Type {
    INVALID = 0,
    PRED = 1,
    S8 = 2,
    S16 = 3,
    S32 = 4,
    S64 = 5,
    U8 = 6,
    U16 = 7,
    U32 = 8,
    U64 = 9,
    F16 = 10,
    F32 = 11,
    F64 = 12,
    BF16 = 13,
    C64 = 14,
    C128 = 15,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PJRT_HostBufferSemantics {
    kImmutableOnlyDuringCall = 0,
    kImmutableUntilTransferCompletes = 1,
    kImmutableZeroCopy = 2,
    kMutableZeroCopy = 3,
}

// --------------------------------- NamedValue --------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union PJRT_NamedValue_Value {
    pub string_value: *const c_char,
    pub int64_value: i64,
    pub int64_array_value: *const i64,
    pub float_value: f32,
    pub bool_value: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PJRT_NamedValue {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub name: *const c_char,
    pub name_size: usize,
    pub value_type: PJRT_NamedValue_Type,
    pub value: PJRT_NamedValue_Value,
    pub value_size: usize,
}

pub(crate) const PJRT_NamedValue_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_NamedValue, value_size, usize);

// ----------------------------------- Program ---------------------------------

#[repr(C)]
pub(crate) struct PJRT_Program {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub code: *mut c_char,
    pub code_size: usize,
    pub format: *const c_char,
    pub format_size: usize,
}
pub(crate) const PJRT_Program_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Program, format_size, usize);

// --------------------------------- Arg Structs -------------------------------

#[repr(C)]
pub(crate) struct PJRT_Error_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub error: *mut PJRT_Error,
}
pub(crate) const PJRT_Error_Destroy_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Error_Destroy_Args, error, *mut PJRT_Error);

#[repr(C)]
pub(crate) struct PJRT_Error_Message_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub error: *const PJRT_Error,
    pub message: *const c_char,
    pub message_size: usize,
}
pub(crate) const PJRT_Error_Message_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Error_Message_Args, message_size, usize);

#[repr(C)]
pub(crate) struct PJRT_Error_GetCode_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub error: *const PJRT_Error,
    pub code: PJRT_Error_Code,
}
pub(crate) const PJRT_Error_GetCode_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Error_GetCode_Args, code, PJRT_Error_Code);

#[repr(C)]
pub(crate) struct PJRT_Plugin_Initialize_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
}
pub(crate) const PJRT_Plugin_Initialize_Args_STRUCT_SIZE: usize = pjrt_struct_size!(
    PJRT_Plugin_Initialize_Args,
    extension_start,
    *mut PJRT_Extension_Base
);

#[repr(C)]
pub(crate) struct PJRT_Event_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub event: *mut PJRT_Event,
}
pub(crate) const PJRT_Event_Destroy_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Event_Destroy_Args, event, *mut PJRT_Event);

#[repr(C)]
pub(crate) struct PJRT_Event_Await_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub event: *mut PJRT_Event,
}
pub(crate) const PJRT_Event_Await_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Event_Await_Args, event, *mut PJRT_Event);

#[repr(C)]
pub(crate) struct PJRT_Client_Create_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub create_options: *const PJRT_NamedValue,
    pub num_options: usize,
    pub kv_get_callback: Option<unsafe extern "C" fn(*mut c_void) -> *mut PJRT_Error>,
    pub kv_get_user_arg: *mut c_void,
    pub kv_put_callback: Option<unsafe extern "C" fn(*mut c_void) -> *mut PJRT_Error>,
    pub kv_put_user_arg: *mut c_void,
    pub client: *mut PJRT_Client,
    pub kv_try_get_callback: Option<unsafe extern "C" fn(*mut c_void) -> *mut PJRT_Error>,
    pub kv_try_get_user_arg: *mut c_void,
}
pub(crate) const PJRT_Client_Create_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Client_Create_Args, kv_try_get_user_arg, *mut c_void);

#[repr(C)]
pub(crate) struct PJRT_Client_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
}
pub(crate) const PJRT_Client_Destroy_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Client_Destroy_Args, client, *mut PJRT_Client);

#[repr(C)]
pub(crate) struct PJRT_Client_PlatformName_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub platform_name: *const c_char,
    pub platform_name_size: usize,
}
pub(crate) const PJRT_Client_PlatformName_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Client_PlatformName_Args, platform_name_size, usize);

#[repr(C)]
pub(crate) struct PJRT_Client_AddressableDevices_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub addressable_devices: *const *mut PJRT_Device,
    pub num_addressable_devices: usize,
}
pub(crate) const PJRT_Client_AddressableDevices_Args_STRUCT_SIZE: usize = pjrt_struct_size!(
    PJRT_Client_AddressableDevices_Args,
    num_addressable_devices,
    usize
);

#[repr(C)]
pub(crate) struct PJRT_Client_Compile_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub program: *const PJRT_Program,
    pub compile_options: *const c_char,
    pub compile_options_size: usize,
    pub executable: *mut PJRT_LoadedExecutable,
}
pub(crate) const PJRT_Client_Compile_Args_STRUCT_SIZE: usize = pjrt_struct_size!(
    PJRT_Client_Compile_Args,
    executable,
    *mut PJRT_LoadedExecutable
);

#[repr(C)]
pub(crate) struct PJRT_Client_BufferFromHostBuffer_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub data: *const c_void,
    pub buffer_type: PJRT_Buffer_Type,
    pub dims: *const i64,
    pub num_dims: usize,
    pub byte_strides: *const i64,
    pub num_byte_strides: usize,
    pub host_buffer_semantics: PJRT_HostBufferSemantics,
    pub device: *mut PJRT_Device,
    pub memory: *mut PJRT_Memory,
    pub device_layout: *mut PJRT_Buffer_MemoryLayout,
    pub done_with_host_buffer: *mut PJRT_Event,
    pub buffer: *mut PJRT_Buffer,
}
pub(crate) const PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE: usize = pjrt_struct_size!(
    PJRT_Client_BufferFromHostBuffer_Args,
    buffer,
    *mut PJRT_Buffer
);

#[repr(C)]
pub(crate) struct PJRT_Device_GetDescription_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device: *mut PJRT_Device,
    pub device_description: *mut PJRT_DeviceDescription,
}
pub(crate) const PJRT_Device_GetDescription_Args_STRUCT_SIZE: usize = pjrt_struct_size!(
    PJRT_Device_GetDescription_Args,
    device_description,
    *mut PJRT_DeviceDescription
);

#[repr(C)]
pub(crate) struct PJRT_DeviceDescription_ToString_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device_description: *mut PJRT_DeviceDescription,
    pub to_string: *const c_char,
    pub to_string_size: usize,
}
pub(crate) const PJRT_DeviceDescription_ToString_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_DeviceDescription_ToString_Args, to_string_size, usize);

#[repr(C)]
pub(crate) struct PJRT_Executable_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_Executable,
}
pub(crate) const PJRT_Executable_Destroy_Args_STRUCT_SIZE: usize = pjrt_struct_size!(
    PJRT_Executable_Destroy_Args,
    executable,
    *mut PJRT_Executable
);

#[repr(C)]
pub(crate) struct PJRT_Executable_NumOutputs_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_Executable,
    pub num_outputs: usize,
}
pub(crate) const PJRT_Executable_NumOutputs_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Executable_NumOutputs_Args, num_outputs, usize);

#[repr(C)]
pub(crate) struct PJRT_Executable_DeserializeAndLoad_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub serialized_executable: *const c_char,
    pub serialized_executable_size: usize,
    pub loaded_executable: *mut PJRT_LoadedExecutable,
    pub overridden_serialized_compile_options: *const c_char,
    pub overridden_serialized_compile_options_size: usize,
}
pub(crate) const PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE: usize = pjrt_struct_size!(
    PJRT_Executable_DeserializeAndLoad_Args,
    overridden_serialized_compile_options_size,
    usize
);

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_LoadedExecutable,
}
pub(crate) const PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE: usize = pjrt_struct_size!(
    PJRT_LoadedExecutable_Destroy_Args,
    executable,
    *mut PJRT_LoadedExecutable
);

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable_GetExecutable_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub loaded_executable: *mut PJRT_LoadedExecutable,
    pub executable: *mut PJRT_Executable,
}
pub(crate) const PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE: usize = pjrt_struct_size!(
    PJRT_LoadedExecutable_GetExecutable_Args,
    executable,
    *mut PJRT_Executable
);

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable_Delete_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_LoadedExecutable,
}
pub(crate) const PJRT_LoadedExecutable_Delete_Args_STRUCT_SIZE: usize = pjrt_struct_size!(
    PJRT_LoadedExecutable_Delete_Args,
    executable,
    *mut PJRT_LoadedExecutable
);

/// `PJRT_ExecuteOptions` matching `OpenXLA` PJRT API v0.x (`struct_size == 112`).
#[repr(C)]
pub(crate) struct PJRT_ExecuteOptions {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub send_callbacks: *mut *mut PJRT_SendCallbackInfo,
    pub recv_callbacks: *mut *mut PJRT_RecvCallbackInfo,
    pub num_send_ops: usize,
    pub num_recv_ops: usize,
    pub launch_id: c_int,
    pub non_donatable_input_indices: *const i64,
    pub num_non_donatable_input_indices: usize,
    pub context: *mut PJRT_ExecuteContext,
    pub call_location: *const c_char,
    pub num_tasks: usize,
    pub task_ids: *mut c_int,
    pub incarnation_ids: *mut i64,
}
pub(crate) const PJRT_ExecuteOptions_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_ExecuteOptions, incarnation_ids, *mut i64);

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable_Execute_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_LoadedExecutable,
    pub options: *mut PJRT_ExecuteOptions,
    pub argument_lists: *const *const *mut PJRT_Buffer,
    pub num_devices: usize,
    pub num_args: usize,
    pub output_lists: *const *mut *mut PJRT_Buffer,
    pub device_complete_events: *mut *mut PJRT_Event,
    pub execute_device: *mut PJRT_Device,
}
pub(crate) const PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE: usize = pjrt_struct_size!(
    PJRT_LoadedExecutable_Execute_Args,
    execute_device,
    *mut PJRT_Device
);

#[repr(C)]
pub(crate) struct PJRT_Buffer_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
}
pub(crate) const PJRT_Buffer_Destroy_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Buffer_Destroy_Args, buffer, *mut PJRT_Buffer);

#[repr(C)]
pub(crate) struct PJRT_Buffer_ElementType_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub buffer_type: PJRT_Buffer_Type,
}
pub(crate) const PJRT_Buffer_ElementType_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Buffer_ElementType_Args, buffer_type, PJRT_Buffer_Type);

#[repr(C)]
pub(crate) struct PJRT_Buffer_Dimensions_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub dims: *const i64,
    pub num_dims: usize,
}
pub(crate) const PJRT_Buffer_Dimensions_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Buffer_Dimensions_Args, num_dims, usize);

#[repr(C)]
pub(crate) struct PJRT_Buffer_OnDeviceSizeInBytes_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub on_device_size_in_bytes: usize,
}
pub(crate) const PJRT_Buffer_OnDeviceSizeInBytes_Args_STRUCT_SIZE: usize = pjrt_struct_size!(
    PJRT_Buffer_OnDeviceSizeInBytes_Args,
    on_device_size_in_bytes,
    usize
);

#[repr(C)]
pub(crate) struct PJRT_Buffer_ToHostBuffer_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub src: *mut PJRT_Buffer,
    pub host_layout: *mut PJRT_Buffer_MemoryLayout,
    pub dst: *mut c_void,
    pub dst_size: usize,
    pub event: *mut PJRT_Event,
}
pub(crate) const PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE: usize =
    pjrt_struct_size!(PJRT_Buffer_ToHostBuffer_Args, event, *mut PJRT_Event);

// --------------------------------- PJRT_Api ----------------------------------

type OpaqueFn = Option<unsafe extern "C" fn(*mut c_void) -> *mut PJRT_Error>;

/// Core prefix of `PJRT_Api` matching `OpenXLA` `pjrt_c_api.h` through
/// `PJRT_Buffer_ToHostBuffer` (offset 600 bytes on 64-bit targets).
///
/// The plugin's reported `struct_size` is validated at runtime to be at least
/// `size_of::<PJRT_Api>()` before any function pointer is dereferenced.
#[repr(C)]
pub(crate) struct PJRT_Api {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub pjrt_api_version: PJRT_Api_Version,

    // Offset 40
    pub PJRT_Error_Destroy: Option<unsafe extern "C" fn(*mut PJRT_Error_Destroy_Args)>,
    pub PJRT_Error_Message: Option<unsafe extern "C" fn(*mut PJRT_Error_Message_Args)>,
    pub PJRT_Error_GetCode:
        Option<unsafe extern "C" fn(*mut PJRT_Error_GetCode_Args) -> *mut PJRT_Error>,

    // Offset 64
    pub PJRT_Plugin_Initialize:
        Option<unsafe extern "C" fn(*mut PJRT_Plugin_Initialize_Args) -> *mut PJRT_Error>,
    pub PJRT_Plugin_Attributes: OpaqueFn,

    // Offset 80
    pub PJRT_Event_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_Event_Destroy_Args) -> *mut PJRT_Error>,
    pub PJRT_Event_IsReady: OpaqueFn,
    pub PJRT_Event_Error: OpaqueFn,
    pub PJRT_Event_Await:
        Option<unsafe extern "C" fn(*mut PJRT_Event_Await_Args) -> *mut PJRT_Error>,
    pub PJRT_Event_OnReady: OpaqueFn,

    // Offset 120
    pub PJRT_Client_Create:
        Option<unsafe extern "C" fn(*mut PJRT_Client_Create_Args) -> *mut PJRT_Error>,
    pub PJRT_Client_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_Client_Destroy_Args) -> *mut PJRT_Error>,
    pub PJRT_Client_PlatformName:
        Option<unsafe extern "C" fn(*mut PJRT_Client_PlatformName_Args) -> *mut PJRT_Error>,
    pub PJRT_Client_ProcessIndex: OpaqueFn,
    pub PJRT_Client_PlatformVersion: OpaqueFn,
    pub PJRT_Client_Devices: OpaqueFn,
    pub PJRT_Client_AddressableDevices:
        Option<unsafe extern "C" fn(*mut PJRT_Client_AddressableDevices_Args) -> *mut PJRT_Error>,
    pub PJRT_Client_LookupDevice: OpaqueFn,
    pub PJRT_Client_LookupAddressableDevice: OpaqueFn,
    pub PJRT_Client_AddressableMemories: OpaqueFn,
    pub PJRT_Client_Compile:
        Option<unsafe extern "C" fn(*mut PJRT_Client_Compile_Args) -> *mut PJRT_Error>,
    pub PJRT_Client_DefaultDeviceAssignment: OpaqueFn,
    pub PJRT_Client_BufferFromHostBuffer:
        Option<unsafe extern "C" fn(*mut PJRT_Client_BufferFromHostBuffer_Args) -> *mut PJRT_Error>,

    // Offset 224
    pub PJRT_DeviceDescription_Id: OpaqueFn,
    pub PJRT_DeviceDescription_ProcessIndex: OpaqueFn,
    pub PJRT_DeviceDescription_Attributes: OpaqueFn,
    pub PJRT_DeviceDescription_Kind: OpaqueFn,
    pub PJRT_DeviceDescription_DebugString: OpaqueFn,
    pub PJRT_DeviceDescription_ToString:
        Option<unsafe extern "C" fn(*mut PJRT_DeviceDescription_ToString_Args) -> *mut PJRT_Error>,

    // Offset 272
    pub PJRT_Device_GetDescription:
        Option<unsafe extern "C" fn(*mut PJRT_Device_GetDescription_Args) -> *mut PJRT_Error>,
    pub PJRT_Device_IsAddressable: OpaqueFn,
    pub PJRT_Device_LocalHardwareId: OpaqueFn,
    pub PJRT_Device_AddressableMemories: OpaqueFn,
    pub PJRT_Device_DefaultMemory: OpaqueFn,
    pub PJRT_Device_MemoryStats: OpaqueFn,

    // Offset 320
    pub PJRT_Memory_Id: OpaqueFn,
    pub PJRT_Memory_Kind: OpaqueFn,
    pub PJRT_Memory_DebugString: OpaqueFn,
    pub PJRT_Memory_ToString: OpaqueFn,
    pub PJRT_Memory_AddressableByDevices: OpaqueFn,

    // Offset 360
    pub PJRT_Executable_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_Executable_Destroy_Args) -> *mut PJRT_Error>,
    pub PJRT_Executable_Name: OpaqueFn,
    pub PJRT_Executable_NumReplicas: OpaqueFn,
    pub PJRT_Executable_NumPartitions: OpaqueFn,
    pub PJRT_Executable_NumOutputs:
        Option<unsafe extern "C" fn(*mut PJRT_Executable_NumOutputs_Args) -> *mut PJRT_Error>,
    pub PJRT_Executable_SizeOfGeneratedCodeInBytes: OpaqueFn,
    pub PJRT_Executable_GetCostAnalysis: OpaqueFn,
    pub PJRT_Executable_OutputMemoryKinds: OpaqueFn,
    pub PJRT_Executable_OptimizedProgram: OpaqueFn,
    pub PJRT_Executable_Serialize: OpaqueFn,

    // Offset 440
    pub PJRT_LoadedExecutable_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Destroy_Args) -> *mut PJRT_Error>,
    pub PJRT_LoadedExecutable_GetExecutable: Option<
        unsafe extern "C" fn(*mut PJRT_LoadedExecutable_GetExecutable_Args) -> *mut PJRT_Error,
    >,
    pub PJRT_LoadedExecutable_AddressableDevices: OpaqueFn,
    pub PJRT_LoadedExecutable_Delete:
        Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Delete_Args) -> *mut PJRT_Error>,
    pub PJRT_LoadedExecutable_IsDeleted: OpaqueFn,
    pub PJRT_LoadedExecutable_Execute:
        Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Execute_Args) -> *mut PJRT_Error>,
    pub PJRT_Executable_DeserializeAndLoad: Option<
        unsafe extern "C" fn(*mut PJRT_Executable_DeserializeAndLoad_Args) -> *mut PJRT_Error,
    >,
    pub PJRT_LoadedExecutable_Fingerprint: OpaqueFn,

    // Offset 504
    pub PJRT_Buffer_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_Destroy_Args) -> *mut PJRT_Error>,
    pub PJRT_Buffer_ElementType:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_ElementType_Args) -> *mut PJRT_Error>,
    pub PJRT_Buffer_Dimensions:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_Dimensions_Args) -> *mut PJRT_Error>,
    pub PJRT_Buffer_UnpaddedDimensions: OpaqueFn,
    pub PJRT_Buffer_DynamicDimensionIndices: OpaqueFn,
    pub PJRT_Buffer_GetMemoryLayout: OpaqueFn,
    pub PJRT_Buffer_OnDeviceSizeInBytes:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_OnDeviceSizeInBytes_Args) -> *mut PJRT_Error>,
    pub PJRT_Buffer_Device: OpaqueFn,
    pub PJRT_Buffer_Memory: OpaqueFn,
    pub PJRT_Buffer_Delete: OpaqueFn,
    pub PJRT_Buffer_IsDeleted: OpaqueFn,
    pub PJRT_Buffer_CopyToDevice: OpaqueFn,
    pub PJRT_Buffer_ToHostBuffer:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_ToHostBuffer_Args) -> *mut PJRT_Error>,
}

/// Entry-point symbol signature exported by PJRT plugin shared libraries.
pub(crate) type GetPjrtApiFn = unsafe extern "C" fn() -> *const PJRT_Api;

/// Snapshot of FFI struct sizes, alignments, and `PJRT_Api` field offsets for ABI invariant tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FfiAbiSnapshot {
    pub pjrt_api_size: usize,
    pub pjrt_api_align: usize,
    pub client_compile_offset: usize,
    pub executable_destroy_offset: usize,
    pub executable_num_outputs_offset: usize,
    pub loaded_executable_get_executable_offset: usize,
    pub loaded_executable_execute_offset: usize,
    pub deserialize_and_load_offset: usize,
    pub buffer_to_host_offset: usize,
    pub program_struct_size: usize,
    pub client_compile_args_struct_size: usize,
    pub executable_num_outputs_args_struct_size: usize,
    pub loaded_executable_get_executable_args_struct_size: usize,
    pub execute_options_struct_size: usize,
    pub execute_args_struct_size: usize,
}

/// Returns compile-time C ABI layout measurements for verification against `pjrt_c_api.h`.
#[must_use]
pub const fn abi_snapshot() -> FfiAbiSnapshot {
    FfiAbiSnapshot {
        pjrt_api_size: size_of::<PJRT_Api>(),
        pjrt_api_align: align_of::<PJRT_Api>(),
        client_compile_offset: offset_of!(PJRT_Api, PJRT_Client_Compile),
        executable_destroy_offset: offset_of!(PJRT_Api, PJRT_Executable_Destroy),
        executable_num_outputs_offset: offset_of!(PJRT_Api, PJRT_Executable_NumOutputs),
        loaded_executable_get_executable_offset: offset_of!(
            PJRT_Api,
            PJRT_LoadedExecutable_GetExecutable
        ),
        loaded_executable_execute_offset: offset_of!(PJRT_Api, PJRT_LoadedExecutable_Execute),
        deserialize_and_load_offset: offset_of!(PJRT_Api, PJRT_Executable_DeserializeAndLoad),
        buffer_to_host_offset: offset_of!(PJRT_Api, PJRT_Buffer_ToHostBuffer),
        program_struct_size: PJRT_Program_STRUCT_SIZE,
        client_compile_args_struct_size: PJRT_Client_Compile_Args_STRUCT_SIZE,
        executable_num_outputs_args_struct_size: PJRT_Executable_NumOutputs_Args_STRUCT_SIZE,
        loaded_executable_get_executable_args_struct_size:
            PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE,
        execute_options_struct_size: PJRT_ExecuteOptions_STRUCT_SIZE,
        execute_args_struct_size: PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pjrt_api_field_offsets_match_openxla_c_abi() {
        assert_eq!(offset_of!(PJRT_Api, PJRT_Error_Destroy), 40);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Error_Message), 48);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Error_GetCode), 56);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Plugin_Initialize), 64);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Event_Destroy), 80);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Event_Await), 104);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Client_Create), 120);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Client_Destroy), 128);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Client_PlatformName), 136);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Client_AddressableDevices), 168);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Client_Compile), 200);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Client_BufferFromHostBuffer), 216);
        assert_eq!(offset_of!(PJRT_Api, PJRT_DeviceDescription_ToString), 264);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Device_GetDescription), 272);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Executable_Destroy), 360);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Executable_NumOutputs), 392);
        assert_eq!(offset_of!(PJRT_Api, PJRT_LoadedExecutable_Destroy), 440);
        assert_eq!(
            offset_of!(PJRT_Api, PJRT_LoadedExecutable_GetExecutable),
            448
        );
        assert_eq!(offset_of!(PJRT_Api, PJRT_LoadedExecutable_Delete), 464);
        assert_eq!(offset_of!(PJRT_Api, PJRT_LoadedExecutable_Execute), 480);
        assert_eq!(
            offset_of!(PJRT_Api, PJRT_Executable_DeserializeAndLoad),
            488
        );
        assert_eq!(offset_of!(PJRT_Api, PJRT_Buffer_Destroy), 504);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Buffer_ElementType), 512);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Buffer_Dimensions), 520);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Buffer_OnDeviceSizeInBytes), 552);
        assert_eq!(offset_of!(PJRT_Api, PJRT_Buffer_ToHostBuffer), 600);
    }

    #[test]
    fn pjrt_arg_struct_sizes_match_openxla_c_abi() {
        assert_eq!(PJRT_Error_Destroy_Args_STRUCT_SIZE, 24);
        assert_eq!(PJRT_Error_Message_Args_STRUCT_SIZE, 40);
        assert_eq!(PJRT_Error_GetCode_Args_STRUCT_SIZE, 28);
        assert_eq!(PJRT_Plugin_Initialize_Args_STRUCT_SIZE, 16);
        assert_eq!(PJRT_Event_Destroy_Args_STRUCT_SIZE, 24);
        assert_eq!(PJRT_Event_Await_Args_STRUCT_SIZE, 24);
        assert_eq!(PJRT_NamedValue_STRUCT_SIZE, 56);
        assert_eq!(PJRT_Program_STRUCT_SIZE, 48);
        assert_eq!(PJRT_Client_Create_Args_STRUCT_SIZE, 88);
        assert_eq!(PJRT_Client_Destroy_Args_STRUCT_SIZE, 24);
        assert_eq!(PJRT_Client_PlatformName_Args_STRUCT_SIZE, 40);
        assert_eq!(PJRT_Client_AddressableDevices_Args_STRUCT_SIZE, 40);
        assert_eq!(PJRT_Client_Compile_Args_STRUCT_SIZE, 56);
        assert_eq!(PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE, 120);
        assert_eq!(PJRT_Device_GetDescription_Args_STRUCT_SIZE, 32);
        assert_eq!(PJRT_DeviceDescription_ToString_Args_STRUCT_SIZE, 40);
        assert_eq!(PJRT_Executable_Destroy_Args_STRUCT_SIZE, 24);
        assert_eq!(PJRT_Executable_NumOutputs_Args_STRUCT_SIZE, 32);
        assert_eq!(PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE, 64);
        assert_eq!(PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE, 24);
        assert_eq!(PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE, 32);
        assert_eq!(PJRT_LoadedExecutable_Delete_Args_STRUCT_SIZE, 24);
        assert_eq!(PJRT_ExecuteOptions_STRUCT_SIZE, 112);
        assert_eq!(PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE, 80);
        assert_eq!(PJRT_Buffer_Destroy_Args_STRUCT_SIZE, 24);
        assert_eq!(PJRT_Buffer_ElementType_Args_STRUCT_SIZE, 28);
        assert_eq!(PJRT_Buffer_Dimensions_Args_STRUCT_SIZE, 40);
        assert_eq!(PJRT_Buffer_OnDeviceSizeInBytes_Args_STRUCT_SIZE, 32);
        assert_eq!(PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE, 56);
    }
}
