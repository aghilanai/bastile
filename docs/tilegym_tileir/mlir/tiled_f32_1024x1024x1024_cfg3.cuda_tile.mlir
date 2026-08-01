cuda_tile.module @kernels {
  entry @_matmul_kernel(%arg0: tile<ptr<f32>>, %arg1: tile<i32>, %arg2: tile<i32>, %arg3: tile<i32>, %arg4: tile<i32>, %arg5: tile<ptr<f32>>, %arg6: tile<i32>, %arg7: tile<i32>, %arg8: tile<i32>, %arg9: tile<i32>, %arg10: tile<ptr<f32>>, %arg11: tile<i32>, %arg12: tile<i32>, %arg13: tile<i32>, %arg14: tile<i32>, %arg15: tile<i32>, %arg16: tile<i32>, %arg17: tile<i32>) optimization_hints=<sm_100 = {num_cta_in_cga = 2, occupancy = 1}> {
    %0 = make_token : token
    %cst_512_i32 = constant <i32: 512> : tile<i32>
    %cst_256_i32 = constant <i32: 256> : tile<i32>
    %assume = assume div_by<16>, %arg0 : tile<ptr<f32>>
    %assume_0 = assume bounded<0, ?>, %arg1 : tile<i32>
    %assume_assume = assume div_by<16>, %assume_0 : tile<i32>
    %assume_1 = assume bounded<0, ?>, %arg2 : tile<i32>
    %assume_assume_2 = assume div_by<16>, %assume_1 : tile<i32>
    %assume_3 = assume bounded<0, ?>, %arg3 : tile<i32>
    %assume_assume_4 = assume div_by<4>, %assume_3 : tile<i32>
    %tview = make_tensor_view %assume, shape = [%assume_assume, %assume_assume_2], strides = [%assume_assume_4, 1] : tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
    %assume_5 = assume div_by<16>, %arg5 : tile<ptr<f32>>
    %assume_6 = assume bounded<0, ?>, %arg6 : tile<i32>
    %assume_assume_7 = assume div_by<16>, %assume_6 : tile<i32>
    %assume_8 = assume bounded<0, ?>, %arg7 : tile<i32>
    %assume_assume_9 = assume div_by<16>, %assume_8 : tile<i32>
    %assume_10 = assume bounded<0, ?>, %arg8 : tile<i32>
    %assume_assume_11 = assume div_by<4>, %assume_10 : tile<i32>
    %tview_12 = make_tensor_view %assume_5, shape = [%assume_assume_7, %assume_assume_9], strides = [%assume_assume_11, 1] : tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
    %assume_13 = assume div_by<16>, %arg10 : tile<ptr<f32>>
    %assume_14 = assume bounded<0, ?>, %arg11 : tile<i32>
    %assume_assume_15 = assume div_by<16>, %assume_14 : tile<i32>
    %assume_16 = assume bounded<0, ?>, %arg12 : tile<i32>
    %assume_assume_17 = assume div_by<16>, %assume_16 : tile<i32>
    %assume_18 = assume bounded<0, ?>, %arg13 : tile<i32>
    %assume_assume_19 = assume div_by<4>, %assume_18 : tile<i32>
    %tview_20 = make_tensor_view %assume_13, shape = [%assume_assume_15, %assume_assume_17], strides = [%assume_assume_19, 1] : tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
    %cst_8_i32 = constant <i32: 8> : tile<i32>
    %blockId_x, %blockId_y, %blockId_z = get_tile_block_id : tile<i32>
    %1 = divi %assume_assume, %cst_512_i32 signed rounding<positive_inf> : tile<i32>
    %2 = divi %assume_assume_9, %cst_256_i32 signed rounding<positive_inf> : tile<i32>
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
    %cst_0_i32_21 = constant <i32: 0> : tile<i32>
    %18 = cmpi less_than %17, %cst_0_i32_21, signed : tile<i32> -> tile<i1>
    %19 = cmpi less_than %3, %cst_0_i32_21, signed : tile<i32> -> tile<i1>
    %20 = xori %18, %19 : tile<i1>
    %21 = cmpi not_equal %17, %cst_0_i32_21, signed : tile<i32> -> tile<i1>
    %22 = andi %20, %21 : tile<i1>
    %23 = addi %17, %3 : tile<i32>
    %24 = select %22, %23, %17 : tile<i1>, tile<i32>
    %25 = divi %24, %7 signed rounding<negative_inf> : tile<i32>
    %pview = make_partition_view %tview : partition_view<tile=(512x64), tensor_view<?x?xf32, strides=[?,1]>>
    %26:2 = get_index_space_shape %pview : partition_view<tile=(512x64), tensor_view<?x?xf32, strides=[?,1]>> -> tile<i32>
    %cst_0_f32 = constant <f32: 0.000000e+00> : tile<512x256xf32>
    %cst_0_i32_22 = constant <i32: 0> : tile<i32>
    %cst_1_i32 = constant <i32: 1> : tile<i32>
    %for = for %loopIdx in (%cst_0_i32_22 to %26#1, step %cst_1_i32) : tile<i32> iter_values(%iterArg0 = %cst_0_f32) -> (tile<512x256xf32>) {
      %pview_24 = make_partition_view %tview : partition_view<tile=(512x64), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>
      %tile, %result_token = load_view_tko weak %pview_24[%16, %loopIdx] token = %0 : partition_view<tile=(512x64), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>, tile<i32> -> tile<512x64xf32>, token
      %28 = ftof %tile  : tile<512x64xf32> -> tile<512x64xtf32>
      %pview_25 = make_partition_view %tview_12 : partition_view<tile=(64x256), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>
      %tile_26, %result_token_27 = load_view_tko weak %pview_25[%loopIdx, %25] token = %0 : partition_view<tile=(64x256), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>, tile<i32> -> tile<64x256xf32>, token
      %29 = ftof %tile_26  : tile<64x256xf32> -> tile<64x256xtf32>
      %30 = mmaf %28, %29, %iterArg0 : tile<512x64xtf32>, tile<64x256xtf32>, tile<512x256xf32>
      continue %30 : tile<512x256xf32>
    }
    %pview_23 = make_partition_view %tview_20 : partition_view<tile=(512x256), tensor_view<?x?xf32, strides=[?,1]>>
    %27 = store_view_tko weak %for, %pview_23[%16, %25] token = %0 : tile<512x256xf32>, partition_view<tile=(512x256), tensor_view<?x?xf32, strides=[?,1]>>, tile<i32> -> token
    return
  }
}
