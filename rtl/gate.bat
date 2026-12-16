@echo off
REM gate.bat <bench> ... : compile every source, then elaborate and run the named benches.
REM Kept separate from run_all.bat so a single change can be gated in a minute instead of twenty.
REM EVERY SOURCE IS COMPILED, INCLUDING THE ONES NO BENCH INSTANTIATES. `axil_regs.sv` was outside this list and a
REM missing declaration inside it went straight to synthesis, where it cost a twenty minute build to learn. Compiling
REM a file costs seconds; not compiling it costs a build.
cd /d %~dp0
set PATH=D:\Xilinx\Vivado\2024.1\bin;%PATH%
set SRC=package\fpg4_pkg.sv registers\axil_regs.sv registers\desc_ram.sv stream\axis_gearbox.sv stream\axis_block_asm.sv stream\out_stream.sv number\payload_dec.sv number\payload_mul.sv number\payload_mul16.sv number\payload_carry16.sv datapath\block_sum16.sv datapath\block_sum_tree.sv number\scale_prod.sv datapath\term_mul.sv datapath\align_shift.sv datapath\acc48.sv datapath\lane.sv number\mag48.sv number\norm_window.sv number\payload_quant.sv number\exp2_rom.sv number\exp2_neg.sv number\div_seq.sv number\softmax_row.sv number\softmax_tap.sv number\hadamard16.sv number\log2_rom.sv number\log2_q24.sv number\quant_shift.sv encoder\amax16.sv encoder\amax16p.sv engine\rng.sv number\scale_snap.sv datapath\lane_array.sv memory\tile_mem.sv memory\tile_mem_bank5.sv memory\tile_mem_bank4.sv memory\tile_bank16.sv stream\dma_bridge.sv engine\forward_seq.sv datapath\acc_store.sv datapath\dz_colsum.sv datapath\grad_relu.sv datapath\grad_window.sv datapath\store_step.sv datapath\db_acc.sv datapath\m_ema.sv datapath\v_ema.sv datapath\v_pow_half.sv datapath\adam_delta.sv datapath\step_at.sv datapath\bfp_round.sv datapath\v_store_r6.sv datapath\inject.sv datapath\decode_at_p.sv datapath\store_project.sv datapath\optim_loop.sv datapath\step_walk.sv datapath\train_seq.sv datapath\rec_fetch.sv datapath\rec_buf.sv datapath\opt_engine.sv datapath\opt_seq.sv datapath\grad_rec.sv datapath\lane_feeder.sv datapath\da_feeder.sv datapath\ans_block16.sv datapath\ans_store.sv datapath\stage_seq.sv datapath\rot_mask.sv datapath\dz_chain.sv datapath\train_step.sv datapath\tr_regs.sv top\train_top.sv top\engine_top.sv stream\out_path.sv engine\relu.sv encoder\enc_block.sv encoder\collector.sv encoder\tile_encode.sv encoder\enc_share.sv encoder\tile_reencode.sv engine\fwd_shell.sv engine\fwd_engine.sv engine\layer_seq.sv engine\run_sel.sv engine\dgemm.sv engine\dw_addr.sv engine\da_addr.sv stream\tile_stream_in.sv engine\engine_core.sv engine\rec_axi_wr.sv stream\pack_unpack.sv stream\weight_merge.sv engine\weight_window.sv engine\weight_axi_rd.sv engine\weight_loader.sv
set TBS=%*
call xvlog.bat --sv %SRC% tb\tb_tile_stream_in.sv tb\tb_stage_fwd.sv tb\tb_term_mul.sv tb\tb_lane.sv tb\tb_lane_array.sv tb\tb_fwd_engine.sv tb\tb_desc_ram.sv tb\tb_layer_seq.sv tb\tb_fwd_model.sv tb\tb_ro_join.sv tb\tb_ro_join_wide.sv tb\tb_img_batch.sv tb\tb_board_path.sv tb\tb_forward_seq.sv tb\tb_dma_bridge.sv tb\tb_axis_gearbox.sv tb\tb_tile_mem.sv tb\tb_tile_mem_bank4.sv tb\tb_tile_bank16.sv tb\tb_axis_block_asm.sv tb\tb_out_stream.sv tb\tb_relu.sv tb\tb_enc_block.sv tb\tb_collector.sv tb\tb_tile_encode.sv tb\tb_amax16p.sv tb\tb_amax256.sv tb\tb_quant_shift.sv tb\tb_payload_quant.sv tb\tb_rng.sv tb\tb_enc_sr.sv tb\tb_exp2_neg.sv tb\tb_div_seq.sv tb\tb_softmax_row.sv tb\tb_softmax_tap.sv tb\tb_hadamard16.sv tb\tb_dz_colsum.sv tb\tb_grad_relu.sv tb\tb_grad_window.sv tb\tb_dgemm.sv tb\tb_dw_addr.sv tb\tb_da_addr.sv tb\tb_store_step.sv tb\tb_db_acc.sv tb\tb_m_ema.sv tb\tb_v_ema.sv tb\tb_v_pow_half.sv tb\tb_adam_delta.sv tb\tb_step_fmt.sv tb\tb_inject.sv tb\tb_decode_at_p.sv tb\tb_store_project.sv tb\tb_optim_loop.sv tb\tb_step_walk.sv tb\tb_train_seq.sv tb\tb_rec_fetch.sv tb\tb_rec_buf.sv tb\tb_opt_engine.sv tb\tb_opt_seq.sv tb\tb_train_state.sv tb\tb_grad_rec.sv tb\tb_lane_feeder.sv tb\tb_encode_dw.sv tb\tb_encode_da.sv tb\tb_ans_block16.sv tb\tb_ans_store.sv tb\tb_stage_seq.sv tb\tb_rot_mask.sv tb\tb_dz_chain.sv tb\tb_train_top.sv tb\tb_tr_regs.sv tb\tb_engine_top.sv tb\tb_grad_walk.sv tb\tb_step_layer.sv tb\tb_log2.sv tb\tb_bwd_walk.sv tb\tb_store5.sv tb\tb_tile_addr.sv tb\tb_rec_axi_wr.sv tb\tb_pack_unpack.sv tb\tb_weight_window.sv tb\tb_weight_axi_rd.sv tb\tb_weight_loader.sv tb\tb_stream_path.sv tb\tb_stream_lanes8.sv tb\tb_stream_lanes16.sv tb\tb_weight_merge.sv tb\tb_stream_model.sv tb\tb_stream_model16.sv tb\tb_tile_reencode.sv tb\tb_stream_restart.sv
if errorlevel 1 goto fail
if "%TBS%"=="" set TBS=tb_term_mul tb_lane_ue6m2 tb_lane_ue5m3 tb_lane_array_ue6m2 tb_lane_array_ue5m3 tb_fwd_engine tb_dma_bridge tb_axis_gearbox tb_axis_block_asm tb_out_stream tb_tile_mem tb_relu tb_tile_mem_bank4 tb_tile_bank16 tb_enc_block_ue6m2 tb_enc_block_ue5m3 tb_collector tb_tile_encode tb_amax16p tb_amax256 tb_qshift_ue6m2 tb_qshift_ue5m3 tb_pquant_ue6m2 tb_pquant_ue5m3 tb_pquant_sr_ue6m2 tb_pquant_sr_ue5m3 tb_rng tb_enc_sr_ue6m2 tb_enc_sr_ue5m3 tb_exp2_neg tb_div_seq tb_softmax_row tb_softmax_tap tb_hadamard16 tb_dz_colsum tb_grad_relu tb_grad_window tb_dgemm tb_dw_addr tb_da_addr tb_store_step tb_db_acc tb_m_ema tb_v_ema tb_v_pow_half tb_adam_delta tb_step_fmt tb_inject tb_decode_at_p tb_store_project tb_optim_loop tb_step_walk tb_train_seq tb_rec_fetch tb_rec_buf tb_opt_engine tb_opt_seq tb_train_state tb_grad_rec tb_encode_dw tb_encode_da tb_ans_block16 tb_ans_store tb_rot_mask tb_dz_chain tb_tr_regs tb_grad_walk tb_step_layer tb_log2 tb_desc_ram tb_layer_seq tb_fwd_model tb_ro_join tb_ro_join_wide tb_img_batch tb_board_path tb_forward_seq tb_bwd_walk tb_store5 tb_tile_addr tb_stage_seq tb_train_top tb_engine_top tb_tile_stream_in tb_lane_feeder tb_stage_fwd tb_rec_axi_wr tb_pack_unpack tb_weight_window tb_weight_axi_rd tb_weight_loader tb_stream_path tb_stream_lanes8 tb_stream_lanes16 tb_weight_merge tb_stream_model tb_stream_model16 tb_tile_reencode tb_stream_restart
for %%T in (%TBS%) do (
  call xelab.bat -debug typical %%T -s snap_%%T
  if errorlevel 1 goto fail
  REM XSIM RETURNS ZERO AFTER A $FATAL. Measured: the bridge bench could not open its vector file, printed Fatal,
  REM and the gate still printed GATES DONE. So the log is searched and not the exit code. A gate that cannot fail
  REM is not a gate.
  call xsim.bat snap_%%T -runall > sim_%%T.log 2>&1
  type sim_%%T.log
  REM FINDSTR RETURNS ZERO WHEN IT FINDS THE STRING, so the two searches read "if not errorlevel 1". My first
  REM version put a bare "if errorlevel 1 goto fail" after the first search, and that fires exactly when the bench
  REM is CLEAN. Measured: the gate stopped after the first bench.
  findstr /C:"Fatal" /C:"FAIL:" sim_%%T.log >nul
  if not errorlevel 1 goto fail
  REM A BENCH MUST PRINT ITS PASS LINE. A bench that dies before its summary has proved nothing.
  findstr /C:" PASS: " sim_%%T.log >nul
  if errorlevel 1 goto fail
)
echo GATES DONE
goto end
:fail
echo GATES FAILED
:end
