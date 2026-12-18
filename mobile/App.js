import React, { useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Image,
  KeyboardAvoidingView,
  Linking,
  Modal,
  Platform,
  SafeAreaView,
  ScrollView,
  StatusBar,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import * as ImagePicker from 'expo-image-picker';

const STORAGE_API_KEY = '@fakenews_api_url';
const STORAGE_DEVICE_KEY = '@fakenews_device_id';
const DEFAULT_API_URL = 'http://192.168.123.146:8000';

const SAMPLE_QUESTIONS = [
  '독도는 국제법상 대한민국 영토인가요?',
  '전자레인지로 데운 음식은 발암물질이 나오나요?',
  '대한민국 헌법 제1조 내용은 무엇인가요?',
];

const BUG_CATEGORIES = ['판정 오류', '근거/출처 오류', 'UI/화면 버그', '응답 지연/에러', '기타'];

const TABS = [
  { key: 'factcheck', label: '팩트체크', desc: '뉴스·주장 진위 검증' },
  { key: 'image', label: 'AI 이미지 판별', desc: '사진 메타데이터·ViT 검사' },
  { key: 'bug', label: '버그 신고', desc: '오판 및 오류 제보' },
];

async function fetchWithTimeout(url, options = {}, timeoutMs = 90000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}
function base64ToBytes(b64) {
    const raw = b64.includes(',') ? b64.split(',').pop() : b64;
    const clean = raw.replace(/[^A-Za-z0-9+/=]/g, '');
    const lookup = new Uint8Array(256);
    const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
    for (let i = 0; i < chars.length; i++) lookup[chars.charCodeAt(i)] = i;

    let padding = 0;
    if (clean.endsWith('==')) padding = 2;
    else if (clean.endsWith('=')) padding = 1;

    const byteLength = (clean.length * 3) / 4 - padding;
    const bytes = new Uint8Array(byteLength);
    let p = 0;

    for (let i = 0; i < clean.length; i += 4) {
        const a = lookup[clean.charCodeAt(i)];
        const b = lookup[clean.charCodeAt(i + 1)];
        const c = lookup[clean.charCodeAt(i + 2)];
        const d = lookup[clean.charCodeAt(i + 3)];
        const triple = (a << 18) | (b << 12) | (c << 6) | d;
        if (p < byteLength) bytes[p++] = (triple >> 16) & 0xff;
        if (p < byteLength) bytes[p++] = (triple >> 8) & 0xff;
        if (p < byteLength) bytes[p++] = triple & 0xff;
    }
    return bytes;
}

function asciiToBytes(str) {
    const bytes = new Uint8Array(str.length);
    for (let i = 0; i < str.length; i++) {
        bytes[i] = str.charCodeAt(i) & 0xff;
    }
    return bytes;
}

function buildMultipartBody(fieldName, fileName, mimeType, fileBytes) {
    const boundary = `----ExpoBoundary${Date.now().toString(16)}`;
    const headerStr =
        `--${boundary}\r\n` +
        `Content-Disposition: form-data; name="${fieldName}"; filename="${fileName}"\r\n` +
        `Content-Type: ${mimeType}\r\n\r\n`;
    const footerStr = `\r\n--${boundary}--\r\n`;

    const headerBytes = asciiToBytes(headerStr);
    const footerBytes = asciiToBytes(footerStr);
    const body = new Uint8Array(headerBytes.length + fileBytes.length + footerBytes.length);
    body.set(headerBytes, 0);
    body.set(fileBytes, headerBytes.length);
    body.set(footerBytes, headerBytes.length + fileBytes.length);

    return { boundary, body };
}

function formatRemaining(seconds) {
  const sec = Math.max(0, parseInt(seconds || 0, 10));
  const hours = Math.floor(sec / 3600);
  const minutes = Math.floor((sec % 3600) / 60);
  if (hours > 0) return `${hours}시간 ${minutes}분`;
  return `${Math.max(1, minutes)}분`;
}

function normalizeFactCheck(data) {
  if (!data || typeof data !== 'object') {
    return { verdict: '분석 완료', summary: '', report: '', claims: [], sources: [] };
  }
  const structured = data.structured_report || data.report_data || {};
  const verdict =
    structured.verdict ||
    data.final_verdict ||
    data.verdict ||
    data.label ||
    '분석 완료';
  const summary =
    structured.summary ||
    structured.one_line_summary ||
    data.summary ||
    '';
  const report =
    data.final_report ||
    data.report ||
    data.answer ||
    data.response ||
    structured.reasoning ||
    structured.explanation ||
    '';

  const rawClaims =
    structured.claims ||
    structured.claim_results ||
    data.claims ||
    data.atomic_claims ||
    [];

  const rawSources =
    structured.sources ||
    structured.citations ||
    data.sources ||
    data.evidences ||
    data.citations ||
    data.documents ||
    [];

  const sources = Array.isArray(rawSources)
    ? rawSources.map((s) => {
        if (typeof s === 'string') return { title: s, url: s.startsWith('http') ? s : '' };
        return {
          title: s.title || s.source || s.name || s.url || '참고 자료',
          url: s.url || s.link || '',
          tier: s.tier !== undefined ? `Tier ${s.tier}` : s.grade || '',
        };
      })
    : [];

  return {
    verdict: String(verdict),
    summary: String(summary || ''),
    report: typeof report === 'string' ? report : JSON.stringify(report, null, 2),
    claims: Array.isArray(rawClaims) ? rawClaims : [],
    sources,
  };
}

function getVerdictStyle(verdictText) {
  const t = String(verdictText || '').toLowerCase();
  if (t.includes('거짓') || t.includes('허위') || t.includes('fake') || t.includes('false')) {
    return { bg: '#FEE2E2', text: '#B91C1C', border: '#FCA5A5' };
  }
  if (t.includes('부분') || t.includes('주의') || t.includes('유보') || t.includes('보류') || t.includes('미확인')) {
    return { bg: '#FEF3C7', text: '#B45309', border: '#FCD34D' };
  }
  if (t.includes('사실') || t.includes('진실') || t.includes('true') || t.includes('real')) {
    return { bg: '#DCFCE7', text: '#15803D', border: '#86EFAC' };
  }
  return { bg: '#E0E7FF', text: '#3730A3', border: '#A5B4FC' };
}

export default function App() {
  const [activeTab, setActiveTab] = useState('factcheck');
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [apiUrl, setApiUrl] = useState(DEFAULT_API_URL);
  const [draftUrl, setDraftUrl] = useState(DEFAULT_API_URL);
  const [serverOnline, setServerOnline] = useState(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [deviceId, setDeviceId] = useState('mobile-user');

  // 1) 팩트체크 상태
  const [question, setQuestion] = useState('');
  const [lastQuestion, setLastQuestion] = useState('');
  const [fcLoading, setFcLoading] = useState(false);
  const [fcResult, setFcResult] = useState(null);
  const [fcError, setFcError] = useState('');

  // 2) AI 이미지 판별 상태
  const [selectedImage, setSelectedImage] = useState(null);
  const [imgLoading, setImgLoading] = useState(false);
  const [imgResult, setImgResult] = useState(null);
  const [imgError, setImgError] = useState('');

  // 3) 버그 신고 상태
  const [bugCategory, setBugCategory] = useState(BUG_CATEGORIES[0]);
  const [bugQuestion, setBugQuestion] = useState('');
  const [bugDesc, setBugDesc] = useState('');
  const [bugLoading, setBugLoading] = useState(false);
  const [bugStatusMsg, setBugStatusMsg] = useState(null);

  useEffect(() => {
    (async () => {
      try {
        const savedUrl = await AsyncStorage.getItem(STORAGE_API_KEY);
        const targetUrl = savedUrl || DEFAULT_API_URL;
        setApiUrl(targetUrl);
        setDraftUrl(targetUrl);

        let savedDevice = await AsyncStorage.getItem(STORAGE_DEVICE_KEY);
        if (!savedDevice) {
          savedDevice = `apk-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
          await AsyncStorage.setItem(STORAGE_DEVICE_KEY, savedDevice);
        }
        setDeviceId(savedDevice);

        checkServerHealth(targetUrl);
      } catch {
        setServerOnline(false);
      }
    })();
  }, []);

  const switchTab = (tabKey) => {
    if (tabKey === 'bug' && !bugQuestion && lastQuestion) {
      setBugQuestion(lastQuestion);
    }
    setActiveTab(tabKey);
    setDrawerOpen(false);
  };

  const checkServerHealth = async (urlToTest) => {
    const clean = (urlToTest || apiUrl).trim().replace(/\/+$/, '');
    try {
      const resp = await fetchWithTimeout(`${clean}/health`, { method: 'GET' }, 5000);
      setServerOnline(resp.ok);
      return resp.ok;
    } catch {
      setServerOnline(false);
      return false;
    }
  };

  const handleSaveServerUrl = async () => {
    const clean = draftUrl.trim().replace(/\/+$/, '');
    if (!clean.startsWith('http://') && !clean.startsWith('https://')) {
      Alert.alert('주소 형식 오류', 'http:// 또는 https:// 로 시작하는 서버 주소를 입력해 주세요.');
      return;
    }
    setApiUrl(clean);
    await AsyncStorage.setItem(STORAGE_API_KEY, clean);
    const ok = await checkServerHealth(clean);
    if (ok) {
      Alert.alert('연결 성공', 'FastAPI 서버와 정상적으로 연결되었습니다.');
      setSettingsOpen(false);
    } else {
      Alert.alert(
        '연결 확인 실패',
        '주소는 저장되었지만 서버 응답이 없습니다.\n1) PC와 폰이 같은 Wi-Fi인지\n2) Docker(8000포트)가 켜져 있는지\n3) Windows 방화벽 8000포트 허용 여부를 확인해 주세요.'
      );
    }
  };

  // --- 탭 1: 팩트체크 실행 ---
  const handleFactCheck = async (overrideQ) => {
    const q = (overrideQ !== undefined ? overrideQ : question).trim();
    if (q.length < 2) {
      Alert.alert('입력 확인', '검증할 뉴스 제목이나 주장을 2자 이상 입력해 주세요.');
      return;
    }
    setQuestion(q);
    setLastQuestion(q);
    setBugQuestion(q);
    setFcLoading(true);
    setFcError('');
    setFcResult(null);

    try {
      const resp = await fetchWithTimeout(
        `${apiUrl}/factcheck`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q }),
        },
        120000
      );
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || `서버 오류 (HTTP ${resp.status})`);
      }
      setFcResult(normalizeFactCheck(data));
      setServerOnline(true);
    } catch (err) {
      setFcError(
        err.name === 'AbortError'
          ? '응답 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요.'
          : `요청 실패: ${err.message}\n(좌측 상단 ☰ 메뉴 또는 ⚙️에서 서버 주소를 확인해 주세요.)`
      );
    } finally {
      setFcLoading(false);
    }
  };

    // --- 탭 2: 갤러리 사진 선택 & 검사 ---
    const handlePickImage = async () => {
        const perm = await ImagePicker.requestMediaLibraryPermissionsAsync();
        if (!perm.granted) {
            Alert.alert('권한 필요', '사진을 선택하려면 갤러리 접근 권한을 허용해 주세요.');
            return;
        }
        const picked = await ImagePicker.launchImageLibraryAsync({
            mediaTypes: ['images'],
            quality: 1,
            base64: true,
        });
        if (!picked.canceled && picked.assets && picked.assets.length > 0) {
            setSelectedImage(picked.assets[0]);
            setImgResult(null);
            setImgError('');
        }
    };

    const handleAnalyzeImage = async () => {
        if (!selectedImage) {
            Alert.alert('사진 미선택', '먼저 검사할 사진을 갤러리에서 선택해 주세요.');
            return;
        }
        if (!selectedImage.base64) {
            Alert.alert('다시 선택 필요', '갤러리에서 사진을 한 번 다시 선택한 뒤 검사해 주세요.');
            return;
        }
        setImgLoading(true);
        setImgError('');
        setImgResult(null);

        try {
            const extMatch = (selectedImage.fileName || selectedImage.uri || '').match(/\.(jpe?g|png|webp)$/i);
            const ext = extMatch ? extMatch[1].toLowerCase() : 'jpg';
            const safeFileName = `upload.${ext}`;
            const mimeMap = { jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png', webp: 'image/webp' };
            const mimeType = selectedImage.mimeType || mimeMap[ext] || 'image/jpeg';

            const fileBytes = base64ToBytes(selectedImage.base64);
            const { boundary, body } = buildMultipartBody('file', safeFileName, mimeType, fileBytes);

            const resp = await fetchWithTimeout(
                `${apiUrl}/image-check`,
                {
                    method: 'POST',
                    headers: {
                        'Content-Type': `multipart/form-data; boundary=${boundary}`,
                    },
                    body,
                },
                120000
            );
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) {
                throw new Error(data.detail || `서버 오류 (HTTP ${resp.status})`);
            }
            setImgResult(data);
            setServerOnline(true);
        } catch (err) {
            setImgError(`이미지 분석 실패: ${err.message}`);
        } finally {
            setImgLoading(false);
        }
    };

  // --- 탭 3: 버그 신고 ---
  const handleSubmitBug = async () => {
    if (bugDesc.trim().length < 5) {
      Alert.alert('내용 부족', '상세 내용을 5자 이상 입력해 주세요.');
      return;
    }
    setBugLoading(true);
    setBugStatusMsg(null);

    try {
      const resp = await fetchWithTimeout(
        `${apiUrl}/bug-report`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            category: bugCategory,
            question: bugQuestion.trim(),
            description: bugDesc.trim(),
            reporter_id: deviceId,
          }),
        },
        15000
      );
      const data = await resp.json().catch(() => ({}));
      if (resp.status === 200) {
        setBugStatusMsg({
          type: 'success',
          text: `신고 접수 완료 (#${data.report_id}). 제보해 주셔서 감사합니다.`,
        });
        setBugDesc('');
      } else if (resp.status === 429) {
        const detail = data.detail || {};
        const rem = formatRemaining(detail.remaining_seconds);
        setBugStatusMsg({
          type: 'warn',
          text: `최근 신고 이력이 있습니다. 약 ${rem} 후에 다시 신고할 수 있습니다.`,
        });
      } else {
        throw new Error(data.detail || `HTTP ${resp.status}`);
      }
    } catch (err) {
      setBugStatusMsg({ type: 'error', text: `신고 전송 실패: ${err.message}` });
    } finally {
      setBugLoading(false);
    }
  };

  const renderFactCheckTab = () => {
    const vStyle = fcResult ? getVerdictStyle(fcResult.verdict) : null;
    return (
      <ScrollView style={styles.content} contentContainerStyle={styles.scrollPad} keyboardShouldPersistTaps="handled">
        <Text style={styles.sectionTitle}>뉴스 · 주장 팩트체크</Text>
        <Text style={styles.sectionSub}>공신력 사료(Tier 0~2)와 실시간 웹 검색으로 진위를 검증합니다.</Text>

        <TextInput
          style={styles.textArea}
          placeholder="검증할 뉴스 제목이나 주장을 입력하세요..."
          placeholderTextColor="#9CA3AF"
          multiline
          value={question}
          onChangeText={setQuestion}
        />

        <TouchableOpacity
          style={[styles.primaryBtn, fcLoading && styles.btnDisabled]}
          onPress={() => handleFactCheck()}
          disabled={fcLoading}
        >
          {fcLoading ? (
            <ActivityIndicator color="#FFFFFF" />
          ) : (
            <Text style={styles.primaryBtnText}>팩트체크 실행</Text>
          )}
        </TouchableOpacity>

        <Text style={styles.chipHeader}>예시 질문</Text>
        <View style={styles.chipWrap}>
          {SAMPLE_QUESTIONS.map((q, i) => (
            <TouchableOpacity key={i} style={styles.sampleChip} onPress={() => handleFactCheck(q)}>
              <Text style={styles.sampleChipText}>{q}</Text>
            </TouchableOpacity>
          ))}
        </View>

        {fcLoading && (
          <View style={styles.loadingBox}>
            <ActivityIndicator size="large" color="#2563EB" />
            <Text style={styles.loadingText}>근거 탐색 및 자가 교정 검증 중입니다...</Text>
          </View>
        )}

        {!!fcError && (
          <View style={styles.errorBox}>
            <Text style={styles.errorText}>{fcError}</Text>
          </View>
        )}

        {fcResult && (
          <View style={styles.resultCard}>
            <View
              style={[
                styles.verdictBadge,
                { backgroundColor: vStyle.bg, borderColor: vStyle.border },
              ]}
            >
              <Text style={[styles.verdictBadgeText, { color: vStyle.text }]}>
                판정: {fcResult.verdict}
              </Text>
            </View>

            {!!fcResult.summary && (
              <View style={styles.block}>
                <Text style={styles.blockTitle}>핵심 요약</Text>
                <Text style={styles.bodyText}>{fcResult.summary}</Text>
              </View>
            )}

            {!!fcResult.report && (
              <View style={styles.block}>
                <Text style={styles.blockTitle}>상세 검증 리포트</Text>
                <Text style={styles.bodyText}>{fcResult.report}</Text>
              </View>
            )}

            {fcResult.claims.length > 0 && (
              <View style={styles.block}>
                <Text style={styles.blockTitle}>주장별 분해 검증</Text>
                {fcResult.claims.map((c, idx) => (
                  <View key={idx} style={styles.subItem}>
                    <Text style={styles.subItemTitle}>
                      {idx + 1}. {typeof c === 'string' ? c : c.claim || c.statement || JSON.stringify(c)}
                    </Text>
                    {typeof c === 'object' && (c.verdict || c.reason) && (
                      <Text style={styles.subItemDesc}>
                        {[c.verdict, c.reason || c.evidence].filter(Boolean).join(' — ')}
                      </Text>
                    )}
                  </View>
                ))}
              </View>
            )}

            {fcResult.sources.length > 0 && (
              <View style={styles.block}>
                <Text style={styles.blockTitle}>참고 근거 ({fcResult.sources.length})</Text>
                {fcResult.sources.map((src, idx) => (
                  <TouchableOpacity
                    key={idx}
                    style={styles.sourceItem}
                    disabled={!src.url}
                    onPress={() => src.url && Linking.openURL(src.url)}
                  >
                    <Text style={styles.sourceTitle}>
                      {src.tier ? `[${src.tier}] ` : ''}
                      {src.title}
                    </Text>
                    {!!src.url && <Text style={styles.sourceUrl} numberOfLines={1}>{src.url}</Text>}
                  </TouchableOpacity>
                ))}
              </View>
            )}
          </View>
        )}
      </ScrollView>
    );
  };

  const renderImageTab = () => {
    const code = imgResult?.verdict_code;
    const imgBadge =
      code === 'AI_GENERATED'
        ? { bg: '#FEE2E2', text: '#B91C1C', border: '#FCA5A5' }
        : code === 'AI_EDITED'
        ? { bg: '#FEF3C7', text: '#B45309', border: '#FCD34D' }
        : { bg: '#DCFCE7', text: '#15803D', border: '#86EFAC' };

    return (
      <ScrollView style={styles.content} contentContainerStyle={styles.scrollPad}>
        <Text style={styles.sectionTitle}>AI 이미지 진위 판별</Text>
        <Text style={styles.sectionSub}>
          사진 파일을 선택하면 EXIF 메타데이터와 ViT 모델로 일반 사진 · 편집 의심 · AI 생성을 분류합니다.
        </Text>

        <TouchableOpacity style={styles.secondaryBtn} onPress={handlePickImage}>
          <Text style={styles.secondaryBtnText}>갤러리에서 사진 선택</Text>
        </TouchableOpacity>

        {selectedImage && (
          <View style={styles.previewWrap}>
            <Image source={{ uri: selectedImage.uri }} style={styles.previewImg} resizeMode="contain" />
            <TouchableOpacity
              style={[styles.primaryBtn, imgLoading && styles.btnDisabled]}
              onPress={handleAnalyzeImage}
              disabled={imgLoading}
            >
              {imgLoading ? (
                <ActivityIndicator color="#FFFFFF" />
              ) : (
                <Text style={styles.primaryBtnText}>사진 검사하기</Text>
              )}
            </TouchableOpacity>
          </View>
        )}

        {!!imgError && (
          <View style={styles.errorBox}>
            <Text style={styles.errorText}>{imgError}</Text>
          </View>
        )}

        {imgResult && (
          <View style={styles.resultCard}>
            <View
              style={[
                styles.verdictBadge,
                { backgroundColor: imgBadge.bg, borderColor: imgBadge.border },
              ]}
            >
              <Text style={[styles.verdictBadgeText, { color: imgBadge.text }]}>
                {imgResult.verdict_label}
              </Text>
            </View>

            <View style={styles.metricRow}>
              <View style={styles.metricBox}>
                <Text style={styles.metricLabel}>AI 생성 확률</Text>
                <Text style={styles.metricValue}>{Number(imgResult.ai_prob || 0).toFixed(1)}%</Text>
              </View>
              <View style={styles.metricBox}>
                <Text style={styles.metricLabel}>일반 사진 확률</Text>
                <Text style={styles.metricValue}>{Number(imgResult.human_prob || 0).toFixed(1)}%</Text>
              </View>
            </View>

            {Array.isArray(imgResult.reasons) && imgResult.reasons.length > 0 && (
              <View style={styles.block}>
                <Text style={styles.blockTitle}>판정 근거</Text>
                {imgResult.reasons.map((r, i) => (
                  <Text key={i} style={styles.bodyText}>• {r}</Text>
                ))}
              </View>
            )}

            {imgResult.metadata && (
              <View style={styles.block}>
                <Text style={styles.blockTitle}>메타데이터 요약</Text>
                <Text style={styles.metaText}>
                  해상도: {imgResult.metadata.width} × {imgResult.metadata.height} ({imgResult.metadata.format})
                  {'\n'}카메라 EXIF: {imgResult.metadata.has_camera_exif ? imgResult.metadata.camera_model || '있음' : '없음'}
                  {imgResult.metadata.software ? `\n소프트웨어: ${imgResult.metadata.software}` : ''}
                </Text>
              </View>
            )}
          </View>
        )}
      </ScrollView>
    );
  };

  const renderBugTab = () => (
    <ScrollView style={styles.content} contentContainerStyle={styles.scrollPad} keyboardShouldPersistTaps="handled">
      <Text style={styles.sectionTitle}>버그 및 오판 신고</Text>
      <Text style={styles.sectionSub}>매크로 방지를 위해 1회 접수 후 24시간 쿨다운이 적용됩니다.</Text>

      <Text style={styles.inputLabel}>신고 유형</Text>
      <View style={styles.chipWrap}>
        {BUG_CATEGORIES.map((cat) => {
          const active = bugCategory === cat;
          return (
            <TouchableOpacity
              key={cat}
              style={[styles.catChip, active && styles.catChipActive]}
              onPress={() => setBugCategory(cat)}
            >
              <Text style={[styles.catChipText, active && styles.catChipTextActive]}>{cat}</Text>
            </TouchableOpacity>
          );
        })}
      </View>

      <Text style={styles.inputLabel}>관련 질문 (선택)</Text>
      <TextInput
        style={styles.textInput}
        placeholder="문제가 발생한 질문"
        placeholderTextColor="#9CA3AF"
        value={bugQuestion}
        onChangeText={setBugQuestion}
      />

      <Text style={styles.inputLabel}>상세 내용 (5자 이상)</Text>
      <TextInput
        style={styles.textArea}
        placeholder="발생한 오류나 오판 내용을 간단히 적어 주세요."
        placeholderTextColor="#9CA3AF"
        multiline
        value={bugDesc}
        onChangeText={setBugDesc}
      />

      <TouchableOpacity
        style={[styles.primaryBtn, bugLoading && styles.btnDisabled]}
        onPress={handleSubmitBug}
        disabled={bugLoading}
      >
        {bugLoading ? (
          <ActivityIndicator color="#FFFFFF" />
        ) : (
          <Text style={styles.primaryBtnText}>신고 접수</Text>
        )}
      </TouchableOpacity>

      {bugStatusMsg && (
        <View
          style={[
            styles.noticeBox,
            bugStatusMsg.type === 'success'
              ? styles.noticeSuccess
              : bugStatusMsg.type === 'warn'
              ? styles.noticeWarn
              : styles.errorBox,
          ]}
        >
          <Text style={styles.bodyText}>{bugStatusMsg.text}</Text>
        </View>
      )}
    </ScrollView>
  );

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="dark-content" backgroundColor="#FFFFFF" />

      {/* 상단 헤더 (좌측 햄버거 메뉴 + 우측 서버 설정) */}
      <View style={styles.header}>
        <View style={styles.headerLeft}>
          <TouchableOpacity
            style={styles.menuBtn}
            onPress={() => setDrawerOpen(true)}
            accessibilityLabel="메뉴 열기"
          >
            <Text style={styles.menuBtnText}>☰</Text>
          </TouchableOpacity>
          <View>
            <Text style={styles.headerTitle}>팩트체크 AI</Text>
            <View style={styles.statusRow}>
              <View
                style={[
                  styles.statusDot,
                  {
                    backgroundColor:
                      serverOnline === true ? '#16A34A' : serverOnline === false ? '#DC2626' : '#9CA3AF',
                  },
                ]}
              />
              <Text style={styles.statusText} numberOfLines={1}>
                {serverOnline === true
                  ? '서버 연결됨'
                  : serverOnline === false
                  ? '서버 미연결'
                  : '연결 확인 중...'}
              </Text>
            </View>
          </View>
        </View>

        <TouchableOpacity style={styles.gearBtn} onPress={() => setSettingsOpen(true)}>
          <Text style={styles.gearBtnText}>⚙️ 설정</Text>
        </TouchableOpacity>
      </View>

      {/* 상단 퀵 탭 바 (하단 홈 버튼 간섭 없음) */}
      <View style={styles.topTabBar}>
        {TABS.map((tab) => {
          const active = activeTab === tab.key;
          return (
            <TouchableOpacity
              key={tab.key}
              style={[styles.topTabItem, active && styles.topTabItemActive]}
              onPress={() => switchTab(tab.key)}
            >
              <Text style={[styles.topTabText, active && styles.topTabTextActive]}>
                {tab.label}
              </Text>
            </TouchableOpacity>
          );
        })}
      </View>

      {/* 본문 */}
      <KeyboardAvoidingView
        style={{ flex: 1 }}
        behavior={Platform.OS === 'ios' ? 'padding' : undefined}
      >
        {activeTab === 'factcheck' && renderFactCheckTab()}
        {activeTab === 'image' && renderImageTab()}
        {activeTab === 'bug' && renderBugTab()}
      </KeyboardAvoidingView>

      {/* 좌측 햄버거 사이드 메뉴 (드로어 모달) */}
      <Modal
        visible={drawerOpen}
        transparent
        animationType="fade"
        onRequestClose={() => setDrawerOpen(false)}
      >
        <View style={styles.drawerBackdrop}>
          <View style={styles.drawerPanel}>
            <View style={styles.drawerHeader}>
              <Text style={styles.drawerTitle}>팩트체크 AI</Text>
              <Text style={styles.drawerSub} numberOfLines={1}>{apiUrl}</Text>
            </View>

            {TABS.map((tab) => {
              const active = activeTab === tab.key;
              return (
                <TouchableOpacity
                  key={tab.key}
                  style={[styles.drawerItem, active && styles.drawerItemActive]}
                  onPress={() => switchTab(tab.key)}
                >
                  <Text style={[styles.drawerItemTitle, active && styles.drawerItemTitleActive]}>
                    {tab.label}
                  </Text>
                  <Text style={styles.drawerItemDesc}>{tab.desc}</Text>
                </TouchableOpacity>
              );
            })}

            <View style={styles.drawerDivider} />

            <TouchableOpacity
              style={styles.drawerItem}
              onPress={() => {
                setDrawerOpen(false);
                setSettingsOpen(true);
              }}
            >
              <Text style={styles.drawerItemTitle}>⚙️ FastAPI 서버 설정</Text>
              <Text style={styles.drawerItemDesc}>IP 주소 변경 및 연결 테스트</Text>
            </TouchableOpacity>

            <TouchableOpacity style={styles.drawerCloseBtn} onPress={() => setDrawerOpen(false)}>
              <Text style={styles.drawerCloseText}>닫기</Text>
            </TouchableOpacity>
          </View>

          <TouchableOpacity
            style={{ flex: 1 }}
            activeOpacity={1}
            onPress={() => setDrawerOpen(false)}
          />
        </View>
      </Modal>

      {/* 서버 주소 설정 모달 */}
      <Modal
        visible={settingsOpen}
        transparent
        animationType="fade"
        onRequestClose={() => setSettingsOpen(false)}
      >
        <View style={styles.modalBackdrop}>
          <View style={styles.modalCard}>
            <Text style={styles.modalTitle}>FastAPI 서버 주소 설정</Text>
            <Text style={styles.modalHelp}>
              같은 Wi-Fi에서는 노트북 내부 IP(예: http://192.168.123.146:8000), 외부 시연 시에는 터널/클라우드 주소를 입력하세요.
            </Text>
            <TextInput
              style={styles.textInput}
              value={draftUrl}
              onChangeText={setDraftUrl}
              autoCapitalize="none"
              autoCorrect={false}
              placeholder="http://192.168.123.146:8000"
            />
            <View style={styles.modalActions}>
              <TouchableOpacity
                style={[styles.secondaryBtn, { flex: 1, marginRight: 8 }]}
                onPress={() => setSettingsOpen(false)}
              >
                <Text style={styles.secondaryBtnText}>닫기</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[styles.primaryBtn, { flex: 1, marginTop: 0 }]}
                onPress={handleSaveServerUrl}
              >
                <Text style={styles.primaryBtnText}>저장 · 테스트</Text>
              </TouchableOpacity>
            </View>
          </View>
        </View>
      </Modal>
    </SafeAreaView>
  );
}

const ANDROID_TOP_PAD = Platform.OS === 'android' ? (StatusBar.currentHeight || 28) + 6 : 0;

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#F8FAFC',
    paddingTop: ANDROID_TOP_PAD,
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 14,
    paddingVertical: 10,
    backgroundColor: '#FFFFFF',
    borderBottomWidth: 1,
    borderBottomColor: '#E2E8F0',
  },
  headerLeft: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  menuBtn: {
    width: 40,
    height: 40,
    borderRadius: 10,
    backgroundColor: '#F1F5F9',
    alignItems: 'center',
    justifyContent: 'center',
    marginRight: 10,
  },
  menuBtnText: {
    fontSize: 20,
    fontWeight: '700',
    color: '#0F172A',
  },
  headerTitle: { fontSize: 18, fontWeight: '700', color: '#0F172A' },
  statusRow: { flexDirection: 'row', alignItems: 'center', marginTop: 2 },
  statusDot: { width: 8, height: 8, borderRadius: 4, marginRight: 6 },
  statusText: { fontSize: 12, color: '#64748B' },
  gearBtn: {
    backgroundColor: '#F1F5F9',
    paddingHorizontal: 11,
    paddingVertical: 8,
    borderRadius: 8,
  },
  gearBtnText: { fontSize: 13, fontWeight: '600', color: '#334155' },
  topTabBar: {
    flexDirection: 'row',
    backgroundColor: '#FFFFFF',
    paddingHorizontal: 10,
    paddingTop: 6,
    borderBottomWidth: 1,
    borderBottomColor: '#E2E8F0',
  },
  topTabItem: {
    flex: 1,
    paddingVertical: 11,
    alignItems: 'center',
    borderBottomWidth: 2,
    borderBottomColor: 'transparent',
  },
  topTabItemActive: {
    borderBottomColor: '#2563EB',
  },
  topTabText: {
    fontSize: 13,
    fontWeight: '600',
    color: '#64748B',
  },
  topTabTextActive: {
    color: '#2563EB',
    fontWeight: '700',
  },
  content: { flex: 1 },
  scrollPad: { padding: 16, paddingBottom: 84 },
  sectionTitle: { fontSize: 18, fontWeight: '700', color: '#0F172A' },
  sectionSub: { fontSize: 13, color: '#64748B', marginTop: 4, marginBottom: 14, lineHeight: 19 },
  inputLabel: { fontSize: 13, fontWeight: '600', color: '#334155', marginTop: 12, marginBottom: 6 },
  textInput: {
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: '#CBD5E1',
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 14,
    color: '#0F172A',
  },
  textArea: {
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: '#CBD5E1',
    borderRadius: 10,
    padding: 12,
    minHeight: 96,
    textAlignVertical: 'top',
    fontSize: 14,
    color: '#0F172A',
  },
  primaryBtn: {
    backgroundColor: '#2563EB',
    borderRadius: 10,
    paddingVertical: 13,
    alignItems: 'center',
    marginTop: 12,
  },
  primaryBtnText: { color: '#FFFFFF', fontSize: 15, fontWeight: '700' },
  secondaryBtn: {
    backgroundColor: '#E2E8F0',
    borderRadius: 10,
    paddingVertical: 12,
    alignItems: 'center',
  },
  secondaryBtnText: { color: '#1E293B', fontSize: 14, fontWeight: '600' },
  btnDisabled: { opacity: 0.6 },
  chipHeader: { fontSize: 12, fontWeight: '600', color: '#64748B', marginTop: 16, marginBottom: 8 },
  chipWrap: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  sampleChip: {
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: '#CBD5E1',
    borderRadius: 16,
    paddingHorizontal: 12,
    paddingVertical: 7,
  },
  sampleChipText: { fontSize: 12, color: '#334155' },
  catChip: {
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: '#CBD5E1',
    borderRadius: 16,
    paddingHorizontal: 12,
    paddingVertical: 7,
  },
  catChipActive: { backgroundColor: '#2563EB', borderColor: '#2563EB' },
  catChipText: { fontSize: 13, color: '#334155' },
  catChipTextActive: { color: '#FFFFFF', fontWeight: '600' },
  loadingBox: { alignItems: 'center', paddingVertical: 28 },
  loadingText: { marginTop: 10, fontSize: 13, color: '#475569' },
  errorBox: {
    backgroundColor: '#FEF2F2',
    borderWidth: 1,
    borderColor: '#FCA5A5',
    borderRadius: 10,
    padding: 12,
    marginTop: 14,
  },
  errorText: { color: '#B91C1C', fontSize: 13, lineHeight: 19 },
  resultCard: {
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: '#E2E8F0',
    borderRadius: 12,
    padding: 14,
    marginTop: 16,
  },
  verdictBadge: {
    borderWidth: 1,
    borderRadius: 8,
    paddingVertical: 8,
    paddingHorizontal: 12,
    alignSelf: 'flex-start',
    marginBottom: 12,
  },
  verdictBadgeText: { fontSize: 15, fontWeight: '700' },
  block: { marginTop: 12, paddingTop: 10, borderTopWidth: 1, borderTopColor: '#F1F5F9' },
  blockTitle: { fontSize: 14, fontWeight: '700', color: '#1E293B', marginBottom: 6 },
  bodyText: { fontSize: 14, color: '#334155', lineHeight: 21 },
  subItem: { backgroundColor: '#F8FAFC', borderRadius: 8, padding: 10, marginTop: 6 },
  subItemTitle: { fontSize: 13, fontWeight: '600', color: '#0F172A' },
  subItemDesc: { fontSize: 12, color: '#475569', marginTop: 4, lineHeight: 18 },
  sourceItem: { paddingVertical: 6 },
  sourceTitle: { fontSize: 13, fontWeight: '600', color: '#1D4ED8' },
  sourceUrl: { fontSize: 11, color: '#64748B', marginTop: 2 },
  previewWrap: { marginTop: 14 },
  previewImg: {
    width: '100%',
    height: 240,
    borderRadius: 10,
    backgroundColor: '#E2E8F0',
  },
  metricRow: { flexDirection: 'row', gap: 10 },
  metricBox: {
    flex: 1,
    backgroundColor: '#F8FAFC',
    borderRadius: 8,
    padding: 12,
    alignItems: 'center',
  },
  metricLabel: { fontSize: 12, color: '#64748B' },
  metricValue: { fontSize: 20, fontWeight: '700', color: '#0F172A', marginTop: 4 },
  metaText: { fontSize: 12, color: '#475569', lineHeight: 19 },
  noticeBox: { borderRadius: 10, padding: 12, marginTop: 14, borderWidth: 1 },
  noticeSuccess: { backgroundColor: '#F0FDF4', borderColor: '#86EFAC' },
  noticeWarn: { backgroundColor: '#FFFBEB', borderColor: '#FCD34D' },
  drawerBackdrop: {
    flex: 1,
    flexDirection: 'row',
    backgroundColor: 'rgba(15, 23, 42, 0.45)',
  },
  drawerPanel: {
    width: '76%',
    maxWidth: 310,
    backgroundColor: '#FFFFFF',
    paddingTop: ANDROID_TOP_PAD + 16,
    paddingHorizontal: 16,
    paddingBottom: 48,
    justifyContent: 'flex-start',
  },
  drawerHeader: {
    paddingBottom: 14,
    marginBottom: 10,
    borderBottomWidth: 1,
    borderBottomColor: '#E2E8F0',
  },
  drawerTitle: { fontSize: 20, fontWeight: '700', color: '#0F172A' },
  drawerSub: { fontSize: 12, color: '#64748B', marginTop: 4 },
  drawerItem: {
    paddingVertical: 12,
    paddingHorizontal: 12,
    borderRadius: 10,
    marginBottom: 6,
  },
  drawerItemActive: {
    backgroundColor: '#EFF6FF',
  },
  drawerItemTitle: { fontSize: 15, fontWeight: '600', color: '#1E293B' },
  drawerItemTitleActive: { color: '#2563EB', fontWeight: '700' },
  drawerItemDesc: { fontSize: 12, color: '#64748B', marginTop: 2 },
  drawerDivider: {
    height: 1,
    backgroundColor: '#E2E8F0',
    marginVertical: 10,
  },
  drawerCloseBtn: {
    marginTop: 'auto',
    backgroundColor: '#F1F5F9',
    borderRadius: 10,
    paddingVertical: 12,
    alignItems: 'center',
  },
  drawerCloseText: { fontSize: 14, fontWeight: '600', color: '#334155' },
  modalBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(15, 23, 42, 0.5)',
    justifyContent: 'center',
    padding: 20,
  },
  modalCard: { backgroundColor: '#FFFFFF', borderRadius: 14, padding: 18 },
  modalTitle: { fontSize: 17, fontWeight: '700', color: '#0F172A', marginBottom: 6 },
  modalHelp: { fontSize: 12, color: '#64748B', lineHeight: 18, marginBottom: 12 },
  modalActions: { flexDirection: 'row', marginTop: 14 },
});
