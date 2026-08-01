cuda_tile.module @kernels {
  entry @_matmul_kernel(%arg0: tile<ptr<f32>>, %arg1: tile<i32>, %arg2: tile<i32>, %arg3: tile<i32>, %arg4: tile<i32>, %arg5: tile<ptr<f32>>, %arg6: tile<i32>, %arg7: tile<i32>, %arg8: tile<i32>, %arg9: tile<i32>, %arg10: tile<ptr<f32>>, %arg11: tile<i32>, %arg12: tile<i32>, %arg13: tile<i32>, %arg14: tile<i32>, %arg15: tile<i32>, %arg16: tile<i32>, %arg17: tile<i32>) optimization_hints=<sm_100 = {num_cta_in_cga = 4, occupancy = 1}> {
    %0 = make_token : token
    %cst_256_i32 = constant <i32: 256> : tile<i32>
    %cst_256_i32_0 = constant <i32: 256> : tile<i32>
    %assume = assume div_by<16>, %arg0 : tile<ptr<f32>>
    %assume_1 = assume bounded<0, ?>, %arg1 : tile<i32>
    %assume_assume = assume div_by<16>, %assume_1 : tile<i32>
    %assume_2 = assume bounded<0, ?>, %arg2 : tile<i32>
    %assume_assume_3 = assume div_by<16>, %assume_2 : tile<i32>
    %assume_4 = assume bounded<0, ?>, %arg3 : tile<i32>
    %assume_assume_5 = assume div_by<4>, %assume_4 : tile<i32>
    %tview = make_tensor_view %assume, shape = [%assume_assume, %assume_assume_3], strides = [%assume_assume_5, 1] : tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
    %assume_6 = assume div_by<16>, %arg5 : tile<ptr<f32>>
    %assume_7 = assume bounded<0, ?>, %arg6 : tile<i32>
    %assume_assume_8 = assume div_by<16>, %assume_7 : tile<i32>
    %assume_9 = assume bounded<0, ?>, %arg7 : tile<i32>
    %assume_assume_10 = assume div_by<16>, %assume_9 : tile<i32>
    %assume_11 = assume bounded<0, ?>, %arg8 : tile<i32>
    %assume_assume_12 = assume div_by<4>, %assume_11 : tile<i32>
    %tview_13 = make_tensor_view %assume_6, shape = [%assume_assume_8, %assume_assume_10], strides = [%assume_assume_12, 1] : tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
    %assume_14 = assume div_by<16>, %arg10 : tile<ptr<f32>>
    %assume_15 = assume bounded<0, ?>, %arg11 : tile<i32>
    %assume_assume_16 = assume div_by<16>, %assume_15 : tile<i32>
    %assume_17 = assume bounded<0, ?>, %arg12 : tile<i32>
    %assume_assume_18 = assume div_by<16>, %assume_17 : tile<i32>
    %assume_19 = assume bounded<0, ?>, %arg13 : tile<i32>
    %assume_assume_20 = assume div_by<4>, %assume_19 : tile<i32>
    %tview_21 = make_tensor_view %assume_14, shape = [%assume_assume_16, %assume_assume_18], strides = [%assume_assume_20, 1] : tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
    %cst_8_i32 = constant <i32: 8> : tile<i32>
    %blockId_x, %blockId_y, %blockId_z = get_tile_block_id : tile<i32>
    %1 = divi %assume_assume, %cst_256_i32 signed rounding<positive_inf> : tile<i32>
    %2 = divi %assume_assume_10, %cst_256_i32_0 signed rounding<positive_inf> : tile<i32>
    %3 = muli %cst_8_i32, %2 : tile<i32>
    %4 = divi %blockId_x, %3 signed rounding<negative_inf> : tile<i32>
    %5 = muli %4, %cst_8_i32 : tile<i32>
    %6 = subi %1, %5 : tile<i32>
    %7 = mini %6, %cst_8_i32 signed : tile<i32>
    %8 = remi %blockId_x, %7 signed : tile<i32>
    %cst_0_i32 = constant <i32: 0> : tile<i32>
    %9 = cmpi less_than %8, %cst_0_i32, signed : tile<i32> -> tile<i1>
    %10 = cmpi less_than %7, %cst_0_i32, signed : tile<i32> -> tile<i1>
    %11 = xori %9, %10 : tile<i1>
    %12 = cmpi not_equal %8, %cst_0_i32, signed : tile<i32> -> tile<i1>
    %13 = andi %11, %12 : tile<i1>
    %14 = addi %8, %7 : tile<i32>
    %15 = select %13, %14, %8 : tile<i1>, tile<i32>
    %16 = addi %5, %15 : tile<i32>
    %17 = remi %blockId_x, %3 signed : tile<i32>
    %cst_0_i32_22 = constant <i32: 0> : tile<i32>
    %18 = cmpi less_than %17, %cst_0_i32_22, signed : tile<i32> -> tile<i1>
    %19 = cmpi less_than %3, %cst_0_i32_22, signed : tile<i32> -> tile<i1>
    %20 = xori %18, %19 : tile<i1>
    %21 = cmpi not_equal %17, %cst_0_i32_22, signed : tile<i32> -> tile<i1>
    %22 = andi %20, %21 : tile<i1>
    %23 = addi %17, %3 : tile<i32>
    %24 = select %22, %23, %17 : tile<i1>, tile<i32>
    %25 = divi %24, %7 signed rounding<negative_inf> : tile<i32>
    %pview = make_partition_view %tview : partition_view<tile=(256x64), tensor_view<?x?xf32, strides=[?,1]>>
    %26:2 = get_index_space_shape %pview : partition_view<tile=(256x64), tensor_view<?x?xf32, strides=[?,1]>> -> tile<i32>
    %cst_0_f32 = constant <f32: 0.000000e+00> : tile<256x256xf32>
    %cst_0_i32_23 = constant <i32: 0> : tile<i32>
    %cst_1_i32 = constant <i32: 1> : tile<i32>
    %for = for %loopIdx in (%cst_0_i32_23 to %26#1, step %cst_1_i32) : tile<i32> iter_values(%iterArg0 = %cst_0_f32) -> (tile<256x256xf32>) {
      %pview_25 = make_partition_view %tview : partition_view<tile=(256x64), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>
      %tile, %result_token = load_view_tko weak %pview_25[%16, %loopIdx] token = %0 : partition_view<tile=(256x64), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>, tile<i32> -> tile<256x64xf32>, token
      %28 = ftof %tile  : tile<256x64xf32> -> tile<256x64xtf32>
      %pview_26 = make_partition_view %tview_13 : partition_view<tile=(64x256), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>
      %tile_27, %result_token_28 = load_view_tko weak %pview_26[%loopIdx, %25] token = %0 : partition_view<tile=(64x256), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>, tile<i32> -> tile<64x256xf32>, token
      %29 = ftof %tile_27  : tile<64x256xf32> -> tile<64x256xtf32>
      %30 = mmaf %28, %29, %iterArg0 : tile<256x64xtf32>, tile<64x256xtf32>, tile<256x256xf32>
      continue %30 : tile<256x256xf32>
    }
    %pview_24 = make_partition_view %tview_21 : partition_view<tile=(256x256), tensor_view<?x?xf32, strides=[?,1]>>
    %27 = store_view_tko weak %for, %pview_24[%16, %25] token = %0 : tile<256x256xf32>, partition_view<tile=(256x256), tensor_view<?x?xf32, strides=[?,1]>>, tile<i32> -> token
    return
  }
}
