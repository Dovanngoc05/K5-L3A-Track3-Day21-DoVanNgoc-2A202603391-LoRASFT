# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

<!-- 3–5 câu: phần nào bị loại, vì sao tool result không được tính loss, điều gì xảy ra nếu dùng mode "everything". -->
 Chỉ 37/1,194 token của lệnh <tool_call> cuối cùng kèm <|im_end|> được tính loss, còn toàn bộ 1,157 token context phía trước (system prompt, schema, yêu cầu user, các lượt gọi tool trước, <tool_response> và prefix <think></think>) đều bị loại khỏi loss. Kết quả tool (<tool_response>) tuyệt đối không được tính loss vì đó là dữ liệu trả về từ database/môi trường chứ không phải lời của model; train lên nó sẽ dạy model tự bịa observation và học vẹt dữ liệu train. Nếu dùng mode everything (1,194/1,194 token), gần 97% gradient bị pha loãng vào prompt/schema và tool output lặp lại, làm train loss giảm giả tạo và dễ khiến model tự sinh tiếp <tool_response> giả lúc inference. Ngoài ra, vì template Qwen3 chỉ chèn <think></think> vào lượt cuối nên render gộp cả trajectory chỉ khớp prefix ở 1/4 lượt, do đó cần tách mỗi quyết định thành một row riêng để giữ prompt_alignment = True.