// A single authenticated Forestcraft weight protocol connection over an ordered WebRTC data channel.
// SSH is used only to exchange this pair's ephemeral SDP descriptions.
package main

import (
	"bytes"
	"crypto/subtle"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/pion/datachannel"
	"github.com/pion/webrtc/v4"
)

const (
	chunkSize  = 32 << 10
	maxFrame   = 512 << 20
	roleLabel  = "forestcraft-weight-v1"
	helloLabel = "forestcraft-pair-v1"
)

var (
	side     = flag.String("side", "", "source or collector")
	work     = flag.String("work", "", "private path for this pairing")
	origin   = flag.Int("origin", 47322, "learner's loopback weight server")
	port     = flag.Int("port", 47326, "collector's private weight port")
	lifetime = flag.Duration("lifetime", 12*time.Minute, "maximum connection lifetime")
)

type dataLink = datachannel.ReadWriteCloserDeadliner
type metadata struct {
	Version int64
	Delta   bool
	Raw     uint64
	Wire    uint64
	SHA256  string
}

func put(name string, x any) error {
	b, err := json.Marshal(x)
	if err != nil {
		return err
	}
	p := filepath.Join(*work, name)
	t, err := os.CreateTemp(*work, ".signal-*")
	if err != nil {
		return err
	}
	defer os.Remove(t.Name())
	if _, err = t.Write(b); err != nil {
		t.Close()
		return err
	}
	if err = t.Close(); err != nil {
		return err
	}
	return os.Rename(t.Name(), p)
}
func logLine(kind string, v any) {
	raw, _ := json.Marshal(map[string]any{"at": float64(time.Now().UnixMilli()) / 1000, "event": kind, "details": v})
	fmt.Println(string(raw))
}
func take(link dataLink, buf []byte) error {
	n, err := link.Read(buf)
	if err != nil {
		return err
	}
	if n != len(buf) {
		return fmt.Errorf("weight message length %d, expected %d", n, len(buf))
	}
	return nil
}
func send(dst io.Writer, p []byte) error {
	n, err := dst.Write(p)
	if err == nil && n != len(p) {
		return io.ErrShortWrite
	}
	return err
}
func readHeader(h []byte) (metadata, error) {
	m := metadata{int64(binary.LittleEndian.Uint64(h)), h[8] == 1, binary.LittleEndian.Uint64(h[9:17]), binary.LittleEndian.Uint64(h[17:25]), hex.EncodeToString(h[25:57])}
	if len(h) != 57 || h[8] > 1 || m.Raw == 0 || m.Wire == 0 || m.Raw > maxFrame || m.Wire > maxFrame {
		return m, errors.New("invalid weight header")
	}
	return m, nil
}
func allowed(header, token []byte) bool {
	return len(header) == 33 && subtle.ConstantTimeCompare(header[:32], token) == 1 && (header[32] == 'D' || header[32] == 'Z')
}
func pump(link dataLink, conn net.Conn, onSource bool, auth, token []byte) error {
	defer link.Close()
	defer conn.Close()
	link.SetReadDeadline(time.Now().Add(10 * time.Second))
	if onSource {
		if err := take(link, auth); err != nil {
			return err
		}
		if !allowed(auth, token) {
			return errors.New("weight authentication failed")
		}
		if err := send(conn, auth); err != nil {
			return err
		}
	} else {
		if !allowed(auth, token) {
			return errors.New("weight authentication failed")
		}
		if err := send(link, auth); err != nil {
			return err
		}
	}
	// Both hops carry the battle trainer's fixed 40-byte request and bounded 57-byte response header.
	req := make([]byte, 40)
	header := make([]byte, 57)
	buf := make([]byte, chunkSize)
	for {
		deadline := time.Now().Add(135 * time.Second)
		link.SetReadDeadline(deadline)
		link.SetWriteDeadline(deadline)
		conn.SetDeadline(deadline)
		if onSource {
			if err := take(link, req); err != nil {
				return err
			}
			if err := send(conn, req); err != nil {
				return err
			}
			if _, err := io.ReadFull(conn, header); err != nil {
				return err
			}
		} else {
			if _, err := io.ReadFull(conn, req); err != nil {
				return err
			}
			if err := send(link, req); err != nil {
				return err
			}
			if err := take(link, header); err != nil {
				return err
			}
		}
		m, err := readHeader(header)
		if err != nil {
			return err
		}
		began := time.Now()
		if onSource {
			err = send(link, header)
		} else {
			err = send(conn, header)
		}
		if err != nil {
			return err
		}
		for remaining := m.Wire; remaining != 0; {
			block := buf[:min(uint64(len(buf)), remaining)]
			if onSource {
				if _, err = io.ReadFull(conn, block); err == nil {
					err = send(link, block)
				}
			} else {
				if err = take(link, block); err == nil {
					err = send(conn, block)
				}
			}
			if err != nil {
				return err
			}
			remaining -= uint64(len(block))
		}
		logLine("weight", map[string]any{"metadata": m, "base_version": int64(binary.LittleEndian.Uint64(req)),
			"codec": string(auth[32:]), "seconds": time.Since(began).Seconds()})
	}
}
func describe(pc *webrtc.PeerConnection, answer bool) error {
	gathered := webrtc.GatheringCompletePromise(pc)
	var s webrtc.SessionDescription
	var err error
	if answer {
		s, err = pc.CreateAnswer(nil)
	} else {
		s, err = pc.CreateOffer(nil)
	}
	if err != nil {
		return err
	}
	if err = pc.SetLocalDescription(s); err != nil {
		return err
	}
	select {
	case <-gathered:
	case <-time.After(18 * time.Second):
		return errors.New("ICE gathering timeout")
	}
	remote := *pc.LocalDescription()
	// Private subnet numbers overlap between Colab runtimes. Signal only actual public candidates.
	lines := strings.Split(remote.SDP, "\r\n")
	kept := lines[:0]
	public := 0
	for _, l := range lines {
		if strings.HasPrefix(l, "a=candidate:") {
			f := strings.Fields(l)
			if len(f) < 8 {
				continue
			}
			addr := net.ParseIP(f[4])
			if addr == nil || !addr.IsGlobalUnicast() || addr.IsPrivate() || (f[7] != "srflx" && f[7] != "host") {
				continue
			}
			public++
		}
		kept = append(kept, l)
	}
	if public == 0 {
		return errors.New("no public ICE candidate")
	}
	remote.SDP = strings.Join(kept, "\r\n")
	return put("local.json", remote)
}
func peer(pc *webrtc.PeerConnection) error {
	until := time.Now().Add(95 * time.Second)
	for time.Now().Before(until) {
		b, err := os.ReadFile(filepath.Join(*work, "peer.json"))
		if os.IsNotExist(err) {
			time.Sleep(150 * time.Millisecond)
			continue
		}
		if err != nil {
			return err
		}
		var s webrtc.SessionDescription
		if err = json.Unmarshal(b, &s); err != nil {
			return err
		}
		return pc.SetRemoteDescription(s)
	}
	return errors.New("peer SDP timed out")
}
func run() error {
	if (*side != "source" && *side != "collector") || !filepath.IsAbs(*work) || (*origin != 47322 && *origin != 47325) || *port != 47326 {
		return errors.New("invalid endpoint settings")
	}
	tokenFile, err := os.ReadFile("/content/sv_rl/.bridge-token")
	if err != nil {
		return err
	}
	token, err := hex.DecodeString(string(bytes.TrimSpace(tokenFile)))
	if err != nil || len(token) != 32 {
		return errors.New("invalid campaign identity")
	}
	settings := webrtc.SettingEngine{}
	settings.DetachDataChannels()
	settings.EnableDataChannelBlockWrite(true)
	settings.SetNetworkTypes([]webrtc.NetworkType{webrtc.NetworkTypeUDP4})
	settings.SetSCTPMaxReceiveBufferSize(8 << 20)
	settings.SetICETimeouts(12*time.Second, 25*time.Second, 3*time.Second)
	api := webrtc.NewAPI(webrtc.WithSettingEngine(settings))
	pc, err := api.NewPeerConnection(webrtc.Configuration{ICEServers: []webrtc.ICEServer{{URLs: []string{"stun:stun.l.google.com:19302"}}}})
	if err != nil {
		return err
	}
	defer pc.Close()
	opened, failed := make(chan struct{}), make(chan struct{})
	var openOnce, failOnce sync.Once
	pc.OnConnectionStateChange(func(st webrtc.PeerConnectionState) {
		if st == webrtc.PeerConnectionStateFailed || st == webrtc.PeerConnectionStateClosed {
			failOnce.Do(func() { close(failed) })
		}
	})
	// No arbitrary forwarding is accepted on this peer. Only two authenticated weight roles and one fixed origin exist.
	sourceSlot := make(chan struct{}, 2)
	pc.OnDataChannel(func(dc *webrtc.DataChannel) {
		if dc.Label() == helloLabel && *side == "collector" {
			dc.OnOpen(func() {
				_, err := dc.Detach()
				if err == nil {
					openOnce.Do(func() { close(opened) })
				}
			})
			return
		}
		if *side != "source" || dc.Label() != roleLabel {
			dc.Close()
			return
		}
		dc.OnOpen(func() {
			l, e := dc.DetachWithDeadline()
			if e != nil {
				return
			}
			select {
			case sourceSlot <- struct{}{}:
			default:
				l.Close()
				return
			}
			defer func() { <-sourceSlot }()
			c, e := net.DialTimeout("tcp4", fmt.Sprintf("127.0.0.1:%d", *origin), 5*time.Second)
			if e == nil {
				e = pump(l, c, true, make([]byte, 33), token)
			} else {
				l.Close()
			}
			if e != nil {
				logLine("source-end", e.Error())
			}
		})
	})
	if *side == "source" {
		dc, e := pc.CreateDataChannel(helloLabel, nil)
		if e != nil {
			return e
		}
		dc.OnOpen(func() {
			_, e := dc.Detach()
			if e == nil {
				openOnce.Do(func() { close(opened) })
			}
		})
		if err = describe(pc, false); err != nil {
			return err
		}
		if err = peer(pc); err != nil {
			return err
		}
	} else {
		if err = peer(pc); err != nil {
			return err
		}
		if err = describe(pc, true); err != nil {
			return err
		}
	}
	select {
	case <-opened:
	case <-failed:
		return errors.New("ICE/DTLS handshake ended")
	case <-time.After(40 * time.Second):
		return errors.New("ICE/DTLS timed out")
	}
	pair, err := pc.SCTP().Transport().ICETransport().GetSelectedCandidatePair()
	if err != nil || pair == nil {
		return errors.New("no nominated direct peer")
	}
	if pair.Remote.Typ == webrtc.ICECandidateTypeRelay || pair.Local.Typ == webrtc.ICECandidateTypeRelay {
		return errors.New("unexpected TURN relay")
	}
	var listener net.Listener
	if *side == "collector" {
		listener, err = net.Listen("tcp4", fmt.Sprintf("127.0.0.1:%d", *port))
		if err != nil {
			return err
		}
		defer listener.Close()
		go func() {
			active := make(chan struct{}, 2)
			for {
				conn, e := listener.Accept()
				if e != nil {
					return
				}
				select {
				case active <- struct{}{}:
				default:
					conn.Close()
					continue
				}
				go func() {
					defer func() { <-active }()
					defer conn.Close()
					h := make([]byte, 33)
					conn.SetReadDeadline(time.Now().Add(6 * time.Second))
					if _, e := io.ReadFull(conn, h); e != nil || !allowed(h, token) {
						return
					}
					dc, e := pc.CreateDataChannel(roleLabel, nil)
					if e != nil {
						return
					}
					defer dc.Close()
					ch := make(chan dataLink, 1)
					dc.OnOpen(func() {
						l, e := dc.DetachWithDeadline()
						if e == nil {
							ch <- l
						}
					})
					select {
					case l := <-ch:
						e = pump(l, conn, false, h, token)
						if e != nil {
							logLine("collector-end", e.Error())
						}
					case <-failed:
					case <-time.After(10 * time.Second):
					}
				}()
			}
		}()
	}
	ready := map[string]any{"pid": os.Getpid(), "at": time.Now().UnixMilli(), "side": *side, "local_candidate": pair.Local.Typ.String(),
		"remote_candidate": pair.Remote.Typ.String(), "network": pair.Remote.Protocol.String(), "dtls": pc.SCTP().Transport().State().String(), "port": *port, "source_port": *origin}
	if err = put("ready.json", ready); err != nil {
		return err
	}
	logLine("ready", ready)
	select {
	case <-failed:
		return errors.New("peer connection closed")
	case <-time.After(*lifetime):
		return nil
	}
}
func main() {
	flag.Parse()
	if err := run(); err != nil {
		logLine("end", err.Error())
		os.Exit(1)
	}
}
