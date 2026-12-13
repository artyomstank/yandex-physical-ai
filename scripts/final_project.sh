#!/usr/bin/env bash
# Команды фактического эксперимента. Запускать из корня проекта.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
pair=ur5e/cup_plate
args=(--robot ur5e --task cup_plate)
P=runs/$pair
D=data/$pair
R=results/$pair
E=runs/ppo_align/last.zip
device=${DEVICE:-mps}

evaluate() {
    python -m physical_ai.evaluate "${args[@]}" --kind "$1" --checkpoint "$2" \
        --episodes "${5:-50}" --seed "$3" --out "$4"
}

scenes() {
    local split=$1 seed=$2 name=$3 path=$4 destination=$5
    python -m experiments.eval_bank "${args[@]}" --kind bc --checkpoint "$path" \
        --parameters "configs/scenes/$split/${split}_"{light,table,camera,physics}_0.json \
        --episodes 50 --seed "$seed" --workers "${WORKERS:-3}" --out "$destination/${name}_$split"
}

collect() {
    python -m physical_ai.data "${args[@]}" --checkpoint "$E" --out "$D/$1" \
        --episodes "$2" --seed "$3" --max-attempts "$4" "${@:5}"
}

fit() {
    python -m physical_ai.bc --train-dir "$D/$2" --val-dir "$D/$3" --out "$P/$1" \
        --seed 0 --device "$device" --cache-frames --epochs "$4" --patience 5 \
        --batch-size 64 --lr 0.0003 "${@:5}"
}

case "${1:-help}" in
    check)
        python -m experiments.submission check .
        ;;
    review)
        # Повтор оценки уже упакованных весов. Сданные результаты остаются на месте.
        A=artifacts/$pair
        out=${2:-review}
        mkdir "$out"
        evaluate rl "$A/rl/last.zip" 60000 "$out/rl.json"
        evaluate bc "$A/baseline/best.ts" 60000 "$out/baseline.json"
        scenes test 60000 proprio "$A/proprio/best.ts" "$out"
        scenes test 60000 aug_small "$A/robust/best.ts" "$out"
        ;;
    ppo)
        # Для независимого обучения нужна чистая копия кода без рабочих каталогов.
        mkdir runs
        for variant in calibrated window reach; do
            case "$variant" in
                calibrated) dir=runs/ppo; suffix='' ;;
                window) dir=runs/ppo_window; suffix=_window; parent=runs/ppo ;;
                reach) dir=runs/ppo_reach; suffix=_reach; parent=runs/ppo_window ;;
            esac
            recipe=configs/ppo_$variant.json
            if [[ "$variant" != calibrated ]]; then
                python -c 'import json,sys
from experiments.ppo_variant import prefill_run
print(prefill_run(json.load(open(sys.argv[1])), *sys.argv[2:]))' "$recipe" "$pair" "$parent" "$dir"
            fi
            python -m physical_ai.train_curriculum --recipe "$recipe" --target "$pair" --out "$dir"
            evaluate rl "$dir/experts/$pair/last.zip" 50000 "$P/rl_eval$suffix.json"
        done
        ;;
    train)
        test -f runs/ppo_window/stage_008/last.zip
        mkdir -p "$R"
        for variant in align short; do
            steps=16384
            if [[ "$variant" == short ]]; then steps=8192; fi
            python -m experiments.train_approach --source runs/ppo_window/stage_008/last.zip \
                --out "runs/ppo_$variant" --seed 7 --reach-steps "$steps" --place-steps 8192
            evaluate rl "runs/ppo_$variant/last.zip" 50000 "$P/rl_eval_ppo_$variant.json"
        done
        python -c 'import json,sys
if json.load(open(sys.argv[1]))["success_rate"] < .8:
    sys.exit("Эксперт не прошёл порог 80%")' "$P/rl_eval_ppo_align.json"
        python -m experiments.scene_banks --out configs/scenes
        for split in train select; do
            python -m experiments.eval_bank "${args[@]}" --kind rl --checkpoint "$E" \
                --split "$split" --no-base --episodes 50 --seed 50000 --workers 4 \
                --out "$P/robust/expert_${split}_bank" --min-success 0.8 \
                --accepted-bank "configs/scenes/${split}_accepted.json"
        done
        collect train 100 1000 500
        collect val 20 10000 100
        collect augmented_train 100 20000 500 --scene-bank configs/scenes/train_accepted.json
        collect augmented_val 20 30000 100 --scene-bank configs/scenes/select_accepted.json
        python -m experiments.subset --full "$D/train" --fraction 0.25 --checkpoint "$E" --out "$D/train_25"
        fit baseline train val 30
        fit proprio train val 30 --use-proprio
        fit proprio_25 train_25 val 30 --use-proprio
        fit robust_aug augmented_train augmented_val 30 --use-proprio
        fit aug_noise augmented_train augmented_val 30 --use-proprio --image-augmentation
        fit aug_shift augmented_train augmented_val 30 --use-proprio --shift-pixels 4
        fit aug_small augmented_train augmented_val 45 --use-proprio --shift-pixels 2
        for model in baseline proprio proprio_25 robust_aug aug_noise aug_shift aug_small; do
            evaluate bc "$P/$model/best.ts" 50000 "$P/preview/$model.json" 3
        done
        for model in baseline proprio_25; do
            evaluate bc "$P/$model/best.ts" 50000 "$P/select_$model.json"
        done
        for model in proprio aug_small; do
            scenes select 50000 "$model" "$P/$model/best.ts" "$P/robust"
        done
        ;;
    final)
        mkdir "$P/final"
        evaluate rl "$E" 60000 "$P/final/rl.json"
        for model in baseline proprio_25; do
            evaluate bc "$P/$model/best.ts" 60000 "$P/final/$model.json"
        done
        for model in proprio aug_small; do
            scenes test 60000 "$model" "$P/$model/best.ts" "$P/robust"
        done
        ;;
    *)
        echo "Использование: bash scripts/final_project.sh {check|review [каталог]|ppo|train|final}"
        ;;
esac
