const express = require("express");
const router = express.Router();
const PCOD = require("../models/Pcod");
const { predictLSTM } = require("../ai/lstmModel");

router.post("/feed-values", async (req, res) => {
    try {
        const { feeds } = req.body;

        if (!feeds?.length) {
            return res.json({ success: false, message: "No data" });
        }

        const existing = await PCOD.find({}, { entry_id: 1 });
        const existingIds = new Set(existing.map((e) => e.entry_id));

        const newData = [];

        for (const feed of feeds) {
            if (existingIds.has(feed.entry_id)) continue;
            if (!feed.field1) continue;

            const values = feed.field1.split(",").map((v) => Number(v.trim()));

            if (values.length < 10) continue;
            if (values.some((v) => Number.isNaN(v))) continue;

            const [f1, f2, f3, f4, f5, f6, f7, f8, clear, nir] = values;

            newData.push({
                entry_id: feed.entry_id,
                f1, f2, f3, f4, f5,
                f6, f7, f8, clear, nir,
            });
        }

        let insertedDocs = [];
        if (newData.length > 0) {
            insertedDocs = await PCOD.insertMany(newData);
        }

        const prediction = await predictLSTM();
        console.log("✅ Prediction:", prediction);

        let status = "Normal";

        if (prediction) {
            const { LH, FSH, AMH, Testosterone, DHEAS } = prediction;

            if (
                LH / FSH > 2 ||
                Testosterone > 70 ||
                AMH > 4 ||
                DHEAS > 350
            ) {
                status = "PCOD Risk";
            }

            const lastRecord =
                insertedDocs.at(-1) || (await PCOD.findOne().sort({ createdAt: -1 }));

            if (lastRecord) {
                await PCOD.findByIdAndUpdate(lastRecord._id, {
                    lh: LH,
                    fsh: FSH,
                    amh: AMH,
                    testosterone: Testosterone,
                    dheas: DHEAS,
                    status,
                });
            }
        }

        res.json({
            success: true,
            prediction,
            status,
            savedCount: insertedDocs.length,
        });
    } catch (err) {
        console.error(err);
        res.json({ success: false, message: err.message });
    }
});

module.exports = router;