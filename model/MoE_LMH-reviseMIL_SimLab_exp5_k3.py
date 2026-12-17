import os
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"


import torch
from openprompt.data_utils import InputExample
import csv
from openprompt.plms import load_plm
from openprompt.prompts import MixedTemplate
from transformers.utils.dummy_pt_objects import PreTrainedModel
from openprompt.prompts import ManualVerbalizer
from openprompt import PromptForClassification
from openprompt import PromptDataLoader
from transformers.tokenization_utils import PreTrainedTokenizer
import torch.nn as nn
from transformers import AdamW
from torch import Tensor
from openprompt.prompts import ManualTemplate
import gc
from transformers import BertConfig
import copy

#graphic card classes and label words
graphic_classes = [
    0,
    1,
    2,
    3,
    4,
    5
]
graphic_label_words={
    0:['A'],
    1:['B'],
    2:['C'],
    3:['D'],
    4:['E'],
    5:['F'],
}
cpu_classes = [
    0,
    1,
    2,
    3,
    4
]
cpu_label_words={
    0:['A'],
    1:['B'],
    2:['C'],
    3:['D'],
    4:['E'],
}
hard_classes = [
    0,
    1,
    2,
    3,
    4,
    5
]
hard_label_words={
    0:['A'],
    1:['B'],
    2:['C'],
    3:['D'],
    4:['E'],
    5:['F'],
}
ram_classes = [
    0,
    1,
    2,
    3,
    4
]
ram_label_words={
    0:['A'],
    1:['B'],
    2:['C'],
    3:['D'],
    4:['E'],
}
scre_classes = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7
]
scre_label_words={
    0:['A'],
    1:['B'],
    2:['C'],
    3:['D'],
    4:['E'],
    5:['F'],
    6:['G'],
    7:['H'],
}

def copy_batch(batch,device):
    n_batch={}
    for key in batch.keys():
        ni=torch.tensor(batch[key],device=device)
        n_batch[key]=ni
    return n_batch
        

def read_data_csv(file):
    dataset = []
    with open(file, newline='') as csvfile:
        reader = csv.reader(csvfile)
        next(reader)  # Skip header
        for idx, row in enumerate(reader):
            # Same CSV layout as the original: index, text, five labels.
            dataset.append(InputExample(guid=idx, text_a=row[1],
                                        label=[int(v) for v in row[2:7]]))
    return dataset


class multiMask_MixTemplateModel(nn.Module):
    def __init__(self,
                plm:PreTrainedModel,
                tokenizer: PreTrainedTokenizer,
                WrapperClass,
                dataset,
                num_expert,
                #classes,
                epoch,
                template_text,
                #shareTemplate,
                #label_words,
                device,
                cpu_classes,
                cpu_label_words,
                graphic_classes,
                grapihc_label_words,
                hardisk_classes,
                hardisk_label_words,
                ram_classes,
                ram_label_words,
                screen_classes,
                screen_label_words,
                ):
        
        super().__init__()
        self.device=device
        
        #self.promptTemplate = shareTemplate
        self.promptTemplate = MixedTemplate(
            model=plm,
            text = template_text,
            tokenizer = tokenizer,
        )

        # 5 verbalizer correpond to 5 attributes(cpu, graphic card, hard disk, ram, screen)
        self.cpu_promptVerbalizer = ManualVerbalizer(
            classes = cpu_classes,
            label_words = cpu_label_words,
            tokenizer = tokenizer,
            multi_token_handler="mean",
        )
        self.cpu_promptVerbalizer.to(device)
        self.graphic_promptVerbalizer = ManualVerbalizer(
            classes = graphic_classes,
            label_words = graphic_label_words,
            tokenizer = tokenizer,
            multi_token_handler="mean",
        )
        self.graphic_promptVerbalizer.to(device)
        self.hardisk_promptVerbalizer = ManualVerbalizer(
            classes = hardisk_classes,
            label_words = hardisk_label_words,
            tokenizer = tokenizer,
            multi_token_handler="mean",
        )
        self.hardisk_promptVerbalizer.to(device)
        self.ram_promptVerbalizer = ManualVerbalizer(
            classes = ram_classes,
            label_words = ram_label_words,
            tokenizer = tokenizer,
            multi_token_handler="mean",
        )
        self.ram_promptVerbalizer.to(device)
        self.screen_promptVerbalizer = ManualVerbalizer(
            classes = screen_classes,
            label_words = screen_label_words,
            tokenizer = tokenizer,
            multi_token_handler="mean",
        )
        self.screen_promptVerbalizer.to(device)

        # Model backbone
        self.promptModel = PromptForClassification(
            template = self.promptTemplate,
            plm = plm,
            #verbalizer = self.promptVerbalizer,
            verbalizer = None,#rewrite model foward function and use the verbalizer outside
        )
        self.promptModel.to(device)

        train_set = dataset['train']
        valid_set = dataset['valid']
        test_set = dataset['test']

        self.train_data_loader = PromptDataLoader(
            dataset = train_set,
            tokenizer = tokenizer,
            template = self.promptTemplate,
            tokenizer_wrapper_class=WrapperClass,
            batch_size=16,
            shuffle=True,
            #max_seq_length=800,
        )
        self.valid_data_loader = PromptDataLoader(
            dataset = valid_set,
            tokenizer = tokenizer,
            template = self.promptTemplate,
            tokenizer_wrapper_class=WrapperClass,
            batch_size=16,
            #max_seq_length=800,
        )
        
        self.test_data_loader = PromptDataLoader(
            dataset = test_set,
            tokenizer = tokenizer,
            template = self.promptTemplate,
            tokenizer_wrapper_class=WrapperClass,
            batch_size=16,
            #max_seq_length=800,
        )
        
        self.k = 3
        self.num_expert = num_expert
        self.MoELMH = nn.ModuleList()#The list containing all expert language modeling heads
        for i in range(num_expert):
            #clone_LMH = type(plm.cls)(BertConfig)
            #clone_LMH = nn.Sequential(
            #    nn.Linear(in_features=768, out_features=768, bias=True),
            #    nn.GELU(),
            #    nn.LayerNorm((768,), eps=1e-12, elementwise_affine=True),
            #    nn.Linear(in_features=768, out_features=28996, bias=True)
            #)
            #clone_LMH.load_state_dict(plm.cls.state_dict())
            
            #model_copy = type(mymodel)() # get a new instance
            #model_copy.load_state_dict(mymodel.state_dict())
            
            #self.MoELMH.append(clone_module(plm.cls))
            self.MoELMH.append(copy.deepcopy(plm.cls))
            self.MoELMH[-1].load_state_dict(plm.cls.state_dict())
            #self.MoELMH.append(clone_LMH)
            self.MoELMH[-1].to(device)
            
            #for n,p in self.MoELMH[-1].named_parameters():
            #    print(p.data_ptr())
            #print('--------------------------')
        
        #for i in range(num_expert):
        #    for n, p in self.MoELMH[i].named_parameters():
        #        print('hjh check is leaf: ',n,', ',p.is_leaf)
        #for n, p in self.promptModel.plm.named_parameters():
        #    print('hjh check is leaf: ',n,', ',p.is_leaf)
        
        
        self.w_gate = nn.Sequential(
            nn.Linear(768, 768),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(768, num_expert, bias=False)
        )
        self.w_gate.to(device)

        self.cross_entropy  = nn.CrossEntropyLoss()
        no_decay = ['bias', 'LayerNorm.weight']
        # it's always good practice to set no decay to biase and LayerNorm parameters
        optimizer_grouped_parameters1 = [
            {'params': [p for n, p in self.promptModel.plm.named_parameters() if not any(nd in n for nd in no_decay)], 'weight_decay': 0.01},
            {'params': [p for n, p in self.promptModel.plm.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
        ]
        
        for i in range(num_expert):
            optimizer_grouped_parameters1.append(
                {'params': [p for n, p in self.MoELMH[i].named_parameters() if not any(nd in n for nd in no_decay)], 'weight_decay': 0.01}
            )
            optimizer_grouped_parameters1.append(
                {'params': [p for n, p in self.MoELMH[i].named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
            )
        
        # Using different optimizer for prompt parameters and model parameters
        optimizer_grouped_parameters2 = [
            {'params': [p for n,p in self.promptModel.template.named_parameters() if "raw_embedding" not in n]}
        ]
        optimizer_grouped_parameters3 = [
            {'params': [p for n,p in self.w_gate.named_parameters() if not any(nd in n for nd in no_decay)], 'weight_decay': 0.01},
            {'params': [p for n,p in self.w_gate.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
        ]
        self.optimizer1 = AdamW(optimizer_grouped_parameters1, lr=1e-5)
        self.optimizer2 = AdamW(optimizer_grouped_parameters2, lr=1e-5)
        self.optimizer3 = AdamW(optimizer_grouped_parameters3, lr=1e-4)
        
        self.epoch=epoch

    def forward(self,batch):
        """outputs=self.promptModel(batch)"""
        #rewrite forward function
        
        outputs = self.promptModel.prompt_model(batch)
        
        #outputs = self.verbalizer.gather_outputs(outputs)
        """replace the following instruction with a MoE-supported operation"""
        #outputs=outputs.logits
        outputs, miloss = self.MoELM(outputs, batch)
        
        """if isinstance(outputs, tuple):
            outputs_at_mask = [self.promptModel.extract_at_mask(output, batch) for output in outputs]
        else:
            outputs_at_mask = self.promptModel.extract_at_mask(outputs, batch)"""
        
        #use 5 verbalizers to replace original one
        #label_words_logits = self.verbalizer.process_outputs(outputs_at_mask, batch=batch)
        outputs_at_mask=torch.transpose(outputs,0,1)
        #cpu: 0/1/2/3
        #graphic: 0/4/5/6
        #hardisk: 1/4/7/8
        #ram: 2/5/7/9
        #screen: 3/6/8/9
        #cpu_outputs_at_mask=outputs_at_mask[0+5]+outputs_at_mask[1+5]+outputs_at_mask[2+5]+outputs_at_mask[3+5]+outputs_at_mask[10-10]
        cpu_outputs_at_mask=outputs_at_mask[10-10]
        cpu_label_words_logits = self.cpu_promptVerbalizer.process_outputs(cpu_outputs_at_mask, batch=batch)
        
        #graphic_outputs_at_mask=outputs_at_mask[0+5]+outputs_at_mask[4+5]+outputs_at_mask[5+5]+outputs_at_mask[6+5]+outputs_at_mask[11-10]
        graphic_outputs_at_mask=outputs_at_mask[11-10]
        graphic_label_words_logits = self.graphic_promptVerbalizer.process_outputs(graphic_outputs_at_mask, batch=batch)
        
        #hardisk_outputs_at_mask=outputs_at_mask[1+5]+outputs_at_mask[4+5]+outputs_at_mask[7+5]+outputs_at_mask[8+5]+outputs_at_mask[12-10]
        hardisk_outputs_at_mask=outputs_at_mask[12-10]
        hardisk_label_words_logits = self.hardisk_promptVerbalizer.process_outputs(hardisk_outputs_at_mask, batch=batch)
        
        #ram_outputs_at_mask=outputs_at_mask[2+5]+outputs_at_mask[5+5]+outputs_at_mask[7+5]+outputs_at_mask[9+5]+outputs_at_mask[13-10]
        ram_outputs_at_mask=outputs_at_mask[13-10]
        ram_label_words_logits = self.ram_promptVerbalizer.process_outputs(ram_outputs_at_mask, batch=batch)
        
        #screen_outputs_at_mask=outputs_at_mask[3+5]+outputs_at_mask[6+5]+outputs_at_mask[8+5]+outputs_at_mask[9+5]+outputs_at_mask[14-10]
        screen_outputs_at_mask=outputs_at_mask[14-10]
        screen_label_words_logits = self.screen_promptVerbalizer.process_outputs(screen_outputs_at_mask, batch=batch)
        
        return cpu_label_words_logits, graphic_label_words_logits, hardisk_label_words_logits,\
                ram_label_words_logits, screen_label_words_logits, miloss

    def MoELM(self, raw_outputs, batch):
        #bsz, mask_num, emb_size = raw_outputs.size()
        #raw_outputs_repre shape: [batch_size, mask_num, hidden_layer_dimension:768]
        raw_outputs_repre = self.promptModel.extract_at_mask(raw_outputs.hidden_states[12],batch)
        bsz, mask_num, emb_size = raw_outputs_repre.size()
        """raw_outputs_repre = raw_outputs_repre.reshape(-1, emb_size)"""
        
        top_k_gates, top_k_indices, miloss = self.top_k_gating(raw_outputs_repre)
        shape=[self.num_expert, bsz, mask_num, 28996]
        raw_outputs = torch.zeros(shape, device=self.device)
        for i in range(self.num_expert):
            raw_outputs[i] = self.MoELMH[i](raw_outputs_repre)
            #print(raw_outputs[i])
        #for i in range(self.num_expert):
        #    for j in range(i+1,self.num_expert):
        #        if(not torch.equal(raw_outputs[i],raw_outputs[j])):
        #            print('hjh found err!')
        #            print(i,j)
                    #print(raw_outputs[i])
                    #print(raw_outputs[j])
        #print('-------------------------------')
        shape=[bsz, mask_num, 28996]
        MoE_outputs = torch.zeros(shape, device=self.device)
        for i in range(bsz):
            for j in range(mask_num):
                for expert in range(len(top_k_indices[i][j])):
                    expert_id=top_k_indices[i][j][expert]
                    MoE_outputs[i][j] = MoE_outputs[i][j] + \
                                top_k_gates[i][j][expert] * \
                                raw_outputs[expert_id][i][j]
        
        return MoE_outputs, miloss
    
    def top_k_gating(self, x):
        logits = self.w_gate(x)

        probs = torch.softmax(logits, dim=2)
        top_k_gates, top_k_indices = probs.topk(self.k, dim=2)
        
        #print(top_k_gates / (top_k_gates.sum(dim=1, keepdim=True) + 1e-6))
        #print('---------------------------------------')
        #print(top_k_gates / (top_k_gates.sum(dim=2, keepdim=True) + 1e-6))
        #print('---------------------------------------')
        
        top_k_gates = top_k_gates / (top_k_gates.sum(dim=2, keepdim=True) + 1e-6)
        #top_k_gates = top_k_gates / (top_k_gates.sum(dim=1, keepdim=True))

        return top_k_gates, top_k_indices, self.compute_miloss(logits, probs, None)
    
    def compute_miloss(self, logits, prob, mask=None):
        bsz, mask_num, num_expert = logits.size()
        logits = logits.reshape(-1,num_expert)
        prob = prob.reshape(-1,num_expert)
        
        log_prob = torch.log_softmax(logits, dim=-1)
        if mask is None:
            p_x = 1 / logits.shape[0]
        else:
            p_x = mask / (mask.sum() + 1e-12)
        p_e = (p_x * prob).sum(0)
        H_e = (p_e * p_e.log()).sum()
        neg_H_e_given_x = (p_x * prob * log_prob).sum()
        miloss = -neg_H_e_given_x + H_e

        return miloss

    def forward_MoE(self, input: Tensor, expert_size: Tensor, num_expert: int, MoELMH):
        output_buf: Tensor = torch.empty((input.size(0), 28996),
                                        device=input.device, dtype=input.dtype)
        #num_linears = num_expert

        expert_size_list: List[int] = expert_size.tolist()
        input_list = input.split(expert_size_list, dim=0)
        output_buf_list = output_buf.split(expert_size_list)
        output_buf_list = list(output_buf_list)

        for i in range(num_expert):
        #    torch.mm(input_list[i], weight[i], out=output_buf_list[i])
            output_buf_list[i]=MoELMH[i](input_list[i])

        #output = output_buf
        output = torch.cat(output_buf_list)
        return output
    
    def set_epoch(self,epoch):
        self.epoch=epoch






TASKS = ['cpu', 'graphic', 'hard', 'ram', 'screen']


@torch.no_grad()
def evaluate(model, data_loader, device, collect_predictions=False):
    model.eval()
    correct = [0] * len(TASKS)
    total = 0
    records = []
    for batch in data_loader:
        batch.to(device)
        outputs = model(batch)[:5]
        labels = batch['label']
        predictions = [logits.argmax(dim=-1) for logits in outputs]
        for j, pred in enumerate(predictions):
            correct[j] += (pred == labels[:, j]).sum().item()
        if collect_predictions:
            for i in range(labels.size(0)):
                record = {'index': total + i}
                for j, task in enumerate(TASKS):
                    record[f'{task}_label'] = labels[i, j].item()
                    record[f'{task}_prediction'] = predictions[j][i].item()
                    record[f'{task}_all_pred'] = outputs[j][i].cpu().tolist()
                records.append(record)
        total += labels.size(0)
    if total == 0:
        raise ValueError('Evaluation dataset is empty.')
    accuracies = {task: correct[j] / total for j, task in enumerate(TASKS)}
    mean_acc = sum(accuracies.values()) / len(TASKS)
    return accuracies, mean_acc, records


if __name__ == '__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(device)
    plm, tokenizer, model_config, WrapperClass = load_plm("bert", "bert-base-cased")
    num_expert = 5
    epoch = 20
    template = '{"soft": "unused unused unused unused"} {"mask"} {"mask"} {"mask"} {"mask"} {"mask"} {"placeholder":"text_a"} {"soft": "unused unused"}'

    dataset = {
        'train': read_data_csv('newdata/train.csv'),
        'valid': read_data_csv('newdata/valid.csv'),
        'test': read_data_csv('newdata/test.csv'),
    }
    result_dir = './result/MoELMH/run2'
    os.makedirs(result_dir, exist_ok=True)
    log_file_name = os.path.join(result_dir, 'log_run2.txt')
    checkpoint_path = os.path.join(result_dir, 'best_model.pt')

    model = multiMask_MixTemplateModel(
        plm, tokenizer, WrapperClass, dataset, num_expert, epoch,
        template, device, cpu_classes, cpu_label_words,
        graphic_classes, graphic_label_words, hard_classes, hard_label_words,
        ram_classes, ram_label_words, scre_classes, scre_label_words
    )

    def log(message):
        print(message)
        with open(log_file_name, 'a') as f:
            f.write(message + '\n')

    best_valid_acc = float('-inf')
    best_epoch = None

    # ----------------------- Train and model selection -----------------------
    for i in range(model.epoch):
        model.train()
        loss_rec = 0.0
        count = 0
        for batch in model.train_data_loader:
            batch.to(device)
            labels = batch['label']
            cpu_logits, graphic_logits, hard_logits, ram_logits, scre_logits, miloss = model(batch)
            cpu_loss = model.cross_entropy(cpu_logits, labels[:, 0])
            graphic_loss = model.cross_entropy(graphic_logits, labels[:, 1])
            hard_loss = model.cross_entropy(hard_logits, labels[:, 2])
            ram_loss = model.cross_entropy(ram_logits, labels[:, 3])
            scre_loss = model.cross_entropy(scre_logits, labels[:, 4])
            shared_loss = cpu_loss + graphic_loss + hard_loss + ram_loss + scre_loss + miloss
            shared_loss.backward()
            for optimizer in (model.optimizer1, model.optimizer2, model.optimizer3):
                optimizer.step()
                optimizer.zero_grad()
            count += 1
            loss_rec += shared_loss.item()
        if count == 0:
            raise ValueError('Training dataset is empty.')
        gc.collect()
        torch.cuda.empty_cache()
        log(f'Epoch {i+1}: average training loss = {loss_rec/count:.6f}')

        # Select the checkpoint using validation task-averaged accuracy only.
        valid_accs, valid_mean_acc, _ = evaluate(model, model.valid_data_loader, device)
        log(f'Epoch {i+1}: validation accuracies = {valid_accs}')
        log(f'Epoch {i+1}: validation task-averaged accuracy = {valid_mean_acc:.6f}')
        if valid_mean_acc > best_valid_acc:
            best_valid_acc = valid_mean_acc
            best_epoch = i + 1
            torch.save({'epoch': best_epoch,
                        'valid_mean_acc': best_valid_acc,
                        'model_state_dict': model.state_dict()}, checkpoint_path)
            log(f'Best checkpoint updated at epoch {best_epoch}')

    # ----------------------- Final test -----------------------
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    del checkpoint
    log(f'Selected epoch: {best_epoch}, validation accuracy: {best_valid_acc:.6f}')
    test_accs, test_mean_acc, records = evaluate(
        model, model.test_data_loader, device, collect_predictions=True)
    for task, acc in test_accs.items():
        log(f'Test {task} accuracy: {acc:.6f}')
    log(f'Test task-averaged accuracy: {test_mean_acc:.6f}')

    save_path = os.path.join(result_dir, 'best_model_test_res.csv')
    with open(save_path, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(save_path)
