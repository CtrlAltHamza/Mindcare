export function adaptFlaskAnalyzeResponse(
    rawPayload: any,
    meta: {
        patientId: string;
        textInput?: string;
        modalities?: string[];
        keystrokeMetrics?: any;
        selfReport?: any;
    }
) {
    // If already in server.ts format, return as-is
    if (rawPayload && rawPayload.fusedDistribution && rawPayload.riskLabel) {
        return rawPayload;
    }

    const r = rawPayload?.result || rawPayload || {};
    const fusion = r.fusion || {};
    const cr = r.clinical_report || {};
    const pm = r.per_modality || {};
    const vision = pm.vision || {};
    const audio = pm.audio || {};
    const text = pm.text || {};
    const explain = text.explainability || {};
    const indAgg = cr.clinical_indicators?.aggregate || {};

    // Build fusedDistribution from fusion.per_modality or fused_state
    const fusedDistribution: Record<string, number> = {};
    const activeState = String(fusion.fused_state || 'normal').toLowerCase();
    const activeConf = Number(fusion.confidence ?? 0.65);

    if (fusion.probabilities && typeof fusion.probabilities === 'object') {
        Object.assign(fusedDistribution, fusion.probabilities);
    } else {
        fusedDistribution[activeState] = Number(activeConf.toFixed(3));
        const rem = Math.max(0, 1 - activeConf);
        fusedDistribution[activeState === 'normal' ? 'sad' : 'normal'] = Number(rem.toFixed(3));
    }

    const tier = String(cr.stepped_care?.tier || fusion.clinical_triage_level || 'LOW_ROUTINE');
    const crisisFlagged = Boolean(r.safety_notice || fusion.urgent || tier.includes('CRISIS') || tier.includes('URGENT'));
    const riskLevel = crisisFlagged ? 5 : tier.includes('MODERATE') ? 3 : 2;
    const riskLabel = crisisFlagged
        ? 'Urgent / Crisis Support Recommended'
        : tier.includes('MODERATE')
            ? 'Moderate Behavioral Distress Indicators'
            : 'Routine / Low Distress Indicators';

    const attendedWords = Array.isArray(explain.attended_words)
        ? explain.attended_words.map((w: any) => ({
            word: w.token || w.word || String(w),
            weight: Number(w.impact_pct ?? w.weight ?? 0) / 100,
        }))
        : [];

    const topDrivers = Object.entries(indAgg)
        .filter(([, v]) => typeof v === 'number' && v > 0.05)
        .sort((a, b) => Number(b) - Number(a))
        .slice(0, 5)
        .map(([k, v]) => ({
            feature: k.replace(/_/g, ' '),
            impact: Number(v),
            channel: k.includes('vocal') || k.includes('speech') ? 'audio' : k.includes('linguistic') || k.includes('anhedonia') ? 'text' : 'vision',
        }));

    const rawWeights = fusion.modality_weights && typeof fusion.modality_weights === 'object'
        ? fusion.modality_weights
        : {};
    const detectedModalities =
        meta.modalities && meta.modalities.length > 0
            ? meta.modalities
            : ['vision', 'audio', 'text'].filter((k) => pm[k] && Object.keys(pm[k]).length > 0);
    const weightText = Number(rawWeights.text ?? (detectedModalities.includes('text') ? 1 : 0));
    const weightAudio = Number(rawWeights.audio ?? (detectedModalities.includes('audio') ? 0.9 : 0));
    const weightVision = Number(rawWeights.vision ?? (detectedModalities.includes('vision') ? 0.7 : 0));
    const weightSum = weightText + weightAudio + weightVision;
    const modalityWeights = {
        text: weightSum > 0 ? Number((weightText / weightSum).toFixed(3)) : 0,
        audio: weightSum > 0 ? Number((weightAudio / weightSum).toFixed(3)) : 0,
        vision: weightSum > 0 ? Number((weightVision / weightSum).toFixed(3)) : 0,
        assessment: 0,
        cognitive: 0,
    };

    return {
        id: `scr-${Math.random().toString(36).slice(2, 10)}`,
        reportId:
            rawPayload?.reportId ||
            rawPayload?.report_id ||
            rawPayload?.result?.report_id ||
            null,
        createdAt: new Date().toISOString(),
        patientId: meta.patientId,
        modalities: detectedModalities,
        textInput: meta.textInput || text.input_text || '',
        transcript: cr.audio_transcript || audio.transcript || '',
        audio_visual_similarity:
            r.audio_visual_similarity !== undefined
                ? r.audio_visual_similarity
                : rawPayload?.audio_visual_similarity ?? null,
        audio_semantic_blended:
            r.audio_semantic_blended !== undefined
                ? r.audio_semantic_blended
                : rawPayload?.audio_semantic_blended ?? null,
        triageDiagnostics: Array.isArray(cr.diagnostics) ? cr.diagnostics : [],
        agentTrace: Array.isArray(cr.agent_trace) ? cr.agent_trace : [],
        visionMetrics: Object.keys(vision).length
            ? {
                ...vision,
                annotated_face_b64_uri: cr.annotated_face_b64_uri || vision.annotated_face_b64_uri || null,
                visual_description: cr.visual_description || '',
                indicators: cr.clinical_indicators?.vision || {},
            }
            : null,
        audioMetrics: Object.keys(audio).length
            ? {
                ...audio,
                audio_heatmap_b64_uri: cr.audio_heatmap_b64_uri || audio.audio_heatmap_b64_uri || null,
                prosody: audio.prosody || {},
                indicators: cr.clinical_indicators?.audio || {},
            }
            : null,
        keystrokeMetrics: meta.keystrokeMetrics || {
            backspace_count: pm.behavioral_context?.clinical_indicators?.backspace_count ?? 0,
            typing_agitation: pm.behavioral_context?.clinical_indicators?.typing_agitation ?? 0,
            typing_retardation: pm.behavioral_context?.clinical_indicators?.typing_retardation ?? 0,
        },

        fusedDistribution,
        riskLevel,
        riskLabel,
        conformalSet: Array.isArray(fusion.prediction_set) ? fusion.prediction_set : [activeState],
        maskedAffect: Boolean((indAgg.masked_affect ?? 0) >= 0.35),
        xaiPayload: {
            modalityWeights,
            topDrivers,
            attendedWords,
            discardedWords: Array.isArray(explain.discarded_words) ? explain.discarded_words : [],
            confidenceTrace: Array.isArray(explain.confidence_trace) ? explain.confidence_trace : [],
            clinicalIndicators: indAgg,
            crossModalCongruence: cr.cross_modal_congruence ?? null,
            languageDetected: text.language_name || text.language || 'Not detected',
            rawFlaskResult: r,
        },
        ragRecommendations: Array.isArray(cr.rag_matches) ? cr.rag_matches : [],
        crisisFlagged,
        crisisScore: crisisFlagged ? 0.95 : 0.0,
        crisisMatches: r.safety_notice ? [r.safety_notice] : [],
        feedbackSummary:
            cr.clinician_summary_text ||
            cr.stepped_care?.summary ||
            'Behavioral screening completed via local MindCare ML pipeline.',
        selfReport: meta.selfReport || null,
    };
}
