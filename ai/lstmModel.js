const tf = require("@tensorflow/tfjs"); // ✅ changed
const PCOD = require("../models/Pcod");

let model;
const timeSteps = 5;

// 🔥 Generate labels (demo purpose)
const generateLabel = (d) => {
    const base =
        (d.f1 + d.f2 + d.f3 + d.f4 + d.f5 + d.f6 + d.f7 + d.f8) / 8;

    return [
        2 + base * 2.5,     // LH
        3 + base * 1.5,     // FSH
        1 + base * 1.2,     // AMH
        20 + base * 12,     // Testosterone
        150 + base * 60     // DHEAS
    ];
};

// ✅ TRAIN
const trainModel = async () => {
    const data = await PCOD.find().sort({ createdAt: 1 });

    if (data.length < 20) {
        console.log("❌ Not enough data");
        return;
    }

    const sequences = [];
    const labels = [];

    for (let i = 0; i < data.length - timeSteps; i++) {
        const seq = [];

        for (let j = 0; j < timeSteps; j++) {
            const d = data[i + j];

            seq.push([
                d.f1, d.f2, d.f3, d.f4, d.f5,
                d.f6, d.f7, d.f8, d.clear, d.nir
            ]);
        }

        sequences.push(seq);

        const last = data[i + timeSteps - 1];
        labels.push(generateLabel(last));
    }

    const xs = tf.tensor3d(sequences);
    const ys = tf.tensor2d(labels);

    model = tf.sequential();

    model.add(tf.layers.lstm({
        units: 64,
        inputShape: [timeSteps, 10]
    }));

    model.add(tf.layers.dense({ units: 32, activation: "relu" }));
    model.add(tf.layers.dense({ units: 5 }));

    model.compile({
        optimizer: "adam",
        loss: "meanSquaredError"
    });

    await model.fit(xs, ys, {
        epochs: 25,
        batchSize: 8
    });

    console.log("✅ LSTM trained (tfjs)");
};

// ✅ INIT
const initModel = async () => {
    if (!model) {
        await trainModel();
    }
};

// ✅ PREDICT
const predictLSTM = async () => {
    await initModel();

    const latest = await PCOD
        .find()
        .sort({ createdAt: -1 })
        .limit(timeSteps);

    if (latest.length < timeSteps) return null;

    const sequence = latest.reverse().map(d => ([
        d.f1, d.f2, d.f3, d.f4, d.f5,
        d.f6, d.f7, d.f8, d.clear, d.nir
    ]));

    const input = tf.tensor3d([sequence]);

    const output = model.predict(input);
    const result = await output.data();

    const [LH, FSH, AMH, Testosterone, DHEAS] = result;

    return {
        LH: +LH.toFixed(2),
        FSH: +FSH.toFixed(2),
        AMH: +AMH.toFixed(2),
        Testosterone: +Testosterone.toFixed(2),
        DHEAS: +DHEAS.toFixed(2)
    };
};

module.exports = { predictLSTM };