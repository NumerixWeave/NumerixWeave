# Stability

`nw-tidist` is at 0.1.0. Every public name is in the **Experimental** tier: it is outside the
release gate and may change or be removed in any minor release without a deprecation period.

| Tier | Names |
|---|---|
| Experimental | `tidist.init` (including its `fence=` argument), `tidist.serial_context`, `tidist.DistributedContext`, `tidist.RankEnvironment`, `tidist.rank_from_environment`, `tidist.TRANSPORT_NAMES`, `tidist.TRANSPORT_ENV`; `tidist.transport`: `Transport`, `Message`, `PendingExchange` (with `fence_seconds`), `BaseTransport` (with `allocate_buffer`), `SerialTransport`, `LoopbackTransport`, `GlooTransport`, `MpiTransport`, `NcclTransport`, `TorchTensorTransport`, `NativeNcclTransport` (the `nccl_native` transport) and `tidist.transport.native_nccl.CudaHaloBuffer`, `create_host_transport`, `fence_from_environment`, `FENCES`, `FENCE_ENV`, `TransportError`, `TransportTimeout`, `TransportUnavailable`, `message_tag`, `split_tag`, `check_tag` and the tag constants; `tidist.transport.torchdist.TorchDistributedTransport`; `tidist.reductions`: `CommReductions`, `fold_rank_order` and the op constants; `tidist.status`: `StepStatus`, `StatusLayout`, `StatusService`, `install_abort_handler` and the layout constants; `tidist.schedule`: `ExchangeSchedule` (with `label`, `profile`, `staging_bytes`, `staging_location`), `ScheduleFactory` (with `label=`, `profile=`, `profile_mode`, `profiles`, `records`), `SchedulePlan`, `ExchangePass`, `Transfer`, `ScheduleError`, `SequenceMismatch`, `plan_rows`, `plan_nodes`, `plan_slab`, `check_descriptors` and the pass and operation constants; `tidist.pack`: `gather_rows`, `scatter_rows`, `add_rows_csr`, `gather_planes`, `scatter_planes`, `component_shape`, `field_dtype`; `tidist.profile`: `ExchangeProfile`, `PassTraffic`, `profile_mode_from_environment`, `check_profile_mode`, `device_sync`, `PHASES`, `PROFILE_ENV`, `PROFILE_MODES`; `tidist.testing`: `run_ranks`, `RankFailure`, `RankTimeout`; `tidist.device`: `bind_from_environment`, `DeviceBinding`, `DeviceBindingError`, `local_rank_from_environment`, `nvidia_smi_device_count`, `verify_binding`, `verify_rank_devices` and the record it returns, `cuda_device_identity`, `cuda_memory_info`, `format_uuid`, `LOCAL_RANK_VARIABLES`; the `python -m tidist.loopback` launcher; the `python -m tidist.selftest` GPU self-test (`tidist.selftest.run`, `tidist.selftest.main`) and its JSON summary |
| Reserved | the transport name `cuda_mpi` (`CudaMpiTransport`): selecting it raises `TransportUnavailable` |

The `nccl` transport is outside the release gate. CI covers its code path in the CPU form
(`TorchTensorTransport` with CPU tensors over gloo); its GPU checks are `python -m
tidist.selftest` and the `gpu`-marked tests, which need two GPUs. Its ordering with the
default `stream` fence rests on Taichi 1.7.4 launching every kernel on the legacy default
stream, which the self-test's ordering check exercises.

Launcher and host properties (the rank count, device binding, the rendezvous variables
`NW_TIDIST_INIT_METHOD`, `MASTER_ADDR`, `MASTER_PORT`, and `NW_TIDIST_TIMEOUT`,
`NW_TIDIST_HOST_BACKEND`, `NW_TIDIST_TRANSPORT`, `NW_TIDIST_NCCL_FENCE`, `NW_TIDIST_PROFILE`,
`NW_LOCAL_RANK`) are documented in this tier only.
