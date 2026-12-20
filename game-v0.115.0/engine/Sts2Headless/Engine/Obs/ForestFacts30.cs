using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using shadowversebydmod.Scripts.Cards.CardCraft.Elfin;
using shadowversebydmod.Scripts.Cards.CardCraft.Token;
using shadowversebydmod.Scripts.Cards.CardCraft.Dragoncraft;
using shadowversebydmod.Scripts.Cards.CardCraft.Abysscraft;
using shadowversebydmod.Scripts.Cards.CardCraft.Portalcraft;
using shadowversebydmod.Scripts.Cards.CardCraft.Havencraft;
using shadowversebydmod.Scripts.Cards.CardCraft.Runecraft;
using shadowversebydmod.Scripts.Cards.CardInterface;
using shadowversebydmod.Scripts.Components.Fusion;
using shadowversebydmod.Scripts.Components.Lastwords;
using shadowversebydmod.Scripts.Powers;
using shadowversebydmod.Scripts.Utils;
using MP = MegaCrit.Sts2.Core.Models.Powers;

namespace Sts2Headless;

public sealed partial class Observation
{
    // Only counts and tests of membership on publicly inspectable piles.
    // Never return the first match, position, random choice, or draw order.
    static bool Machina30(CardModel c) => c is ShadowverseCard sv && sv.HasRace("Machina");
    static bool Fetch30(CardModel c) => c.Type == CardType.Attack && !c.EnergyCost.CostsX && c.EnergyCost.GetResolved() <= 1;
    static bool Resurrect30(CardModel c, bool powers) => c.Type == CardType.Attack || powers && c.Type == CardType.Power;
    static int Grass30(CardModel c, PlayerCombatState pcs)
    {
        int combo = Combo30(c);
        return pcs.DrawPile.Cards.Concat(pcs.DiscardPile.Cards)
            .Count(x => x.Type == CardType.Attack && !x.EnergyCost.CostsX && x.EnergyCost.Canonical <= combo);
    }
    static int Garden30(ShadowverseCard c) =>
        c.Components.OfType<FusionComponent>().Any(f => f.FusedCardIds.Count > 0)
            ? c.DynamicVars["FusedCards"].IntValue : c.DynamicVars.Cards.IntValue;
    static int GeneratedFairies30(PlayerCombatState pcs) =>
        pcs.DrawPile.Cards.Count(x => x.GetType() == typeof(Fairy)) + pcs.DiscardPile.Cards.Count(x => x.GetType() == typeof(Fairy));
    static int ReturnTargets30(ShadowverseCard c, PlayerCombatState pcs) =>
        pcs.DiscardPile.Cards.Count(x => x.Type == CardType.Attack) +
            (c.IsSuperEvolved ? pcs.ExhaustPile.Cards.Count(x => x.Type == CardType.Attack) : 0);

    // The tracker can be initialized lazily in OnPlay. Count only completed,
    // public, friendly power plays, including crystallized powers. Do not
    // call EnsureInitialized or write a history entry during observation.
    static int DistinctPowers30(CardModel c)
    {
        if (!c.IsMutable || c.CombatState == null) return 0;
        var owner = c.Owner;
        var tracker = owner.Creature.GetPower<SukunaMightyMalletTrackerPower>();
        if (tracker is { HistoryInitialized: true }) return tracker.DistinctPowerCardCount;
        var seen = tracker == null ? new HashSet<string>(StringComparer.Ordinal)
            : tracker.SerializedPowerCardIds.Split('\n', StringSplitOptions.RemoveEmptyEntries).ToHashSet(StringComparer.Ordinal);
        foreach (var entry in MegaCrit.Sts2.Core.Combat.CombatManager.Instance.History.CardPlaysFinished)
        {
            var play = entry.CardPlay;
            if (play.Player.NetId == owner.NetId && play.Card.Owner.NetId == owner.NetId &&
                (play.Card.Type == CardType.Power || (play.Card is shadowversebydmod.Scripts.Components.Crystallizes.ICrystallizable && play.ResultPile == PileType.None)))
                seen.Add(play.Card.Id.Entry);
        }
        return seen.Count;
    }

    // 28..29 are conditional facts identified by the model ID. Hand-only
    // queries below mirror the native selector; an optional choice has an
    // available count here and is not forced into the immediate gains.
    void WriteForestFacts30(ShadowverseCard c, bool inHand, float hits, CardModel? from)
    {
        var original = from ?? c;
        switch (c)
        {
            case GardenAllure:
                _y[6] = Garden30(c);
                return;
            case ElderSagebrush or AmbushFromAbove or QuietEncouragement:
                _y[6] = hits;
                _y[7] = Combo30(original);
                return;
            case WildwoodMatriarch:
                _y[6] = Guardians30(original);
                _y[7] = _y[6] >= 3 ? 1 : 0;
                return;
            case ElfSong:
                _y[6] = c.DynamicVars["DexterityPower"].IntValue;
                _y[7] = Combo30(original) >= 3 ? 1 : 0;
                return;
            case SaplingSteward s:
                _y[6] = s.DynamicVars[ExhaustiveVariable.Key].IntValue;
                _y[7] = s.Shadowversebydmod_SaplingStewardSuperEvolveExhaustiveApplied ? 1 : 0;
                return;
            case ManamelSuperCutest:
                if (inHand && c.IsUpgradable)
                    _y[7] = SeriesDamage30(c, null, c.DynamicVars.Damage.BaseValue, true);
                return;
            case CometDrive:
                _y[6] = UpgradedOthers30(original);
                return;
            case WhirlwindAssault w:
                if (original.IsMutable && original.CombatState != null)
                {
                    // N is a custom preview, its printed BaseValue stays zero.
                    int n = w.Owner.Creature.GetPower<WhirlwindAssaultTrackerPower>()?.PlayCount ?? 0;
                    _f[7] = n;
                    _y[6] = w.IsUpgraded && Combo30(original) >= 5 ? 1 : 0;
                    _y[7] = w.ReturnAfterTurn == 0 ? 0 : Math.Max(1, w.ReturnAfterTurn - w.Owner.PlayerCombatState!.TurnNumber);
                }
                return;
            case SukunaMightyMalleteer:
                _y[6] = DistinctPowers30(original);
                return;
            case MiracleHarvest:
                if (original.IsMutable && original.CombatState != null)
                {
                    _y[6] = FairyPlayedThisCombat.GetCount(c.Owner);
                    _y[7] = _y[6] >= 10 ? 2 : _y[6] >= 5 ? 1 : 0;
                }
                return;
        }
        if ((!inHand && from == null) || original.Owner?.PlayerCombatState is not { } pcs) return;
        var hand = pcs.Hand.Cards;
        var draw = pcs.DrawPile.Cards;
        var discard = pcs.DiscardPile.Cards;
        switch (c)
        {
            case DancingFairy:
                _y[6] = hand.Count(x => x != original && x.Type == CardType.Attack &&
                    (x.DynamicVars.ContainsKey("Damage") || x.DynamicVars.ContainsKey("Block")));
                _y[7] = Combo30(original) < 3 ? 1 : 0;
                break;
            case DwarvenMalletman:
                _y[6] = c.TargetType == TargetType.AllEnemies ? 1 : 0;
                break;
            case GuardOfTheMachinatree or NaturesGuidance:
                _y[6] = discard.Count(DiscardAttackOrPowerReturnHelper.IsCandidate);
                if (c is GuardOfTheMachinatree)
                    _y[7] = discard.Count(x => DiscardAttackOrPowerReturnHelper.IsCandidate(x) && Machina30(x));
                break;
            case IrongliderElf:
                _y[6] = draw.Count(Machina30) + discard.Count(Machina30);
                break;
            case DivineSmithing:
                _y[6] = GeneratedFairies30(pcs);
                _y[7] = hand.Count(x => x != original && LegacyElfCardPredicates.IsToken(x));
                break;
            case FragrantwoodWhispers:
                _y[6] = OthersInHand(pcs, original);
                _y[7] = draw.Count;
                break;
            case HarvestSeason:
                _y[6] = c.DynamicVars.Cards.IntValue + (Combo30(original) >= 4 ? 1 : 0);
                break;
            case CuriosityAbounds:
                _y[6] = draw.Count(Fetch30);
                break;
            case Homecoming:
                _y[6] = ReturnTargets30(c, pcs);
                _y[7] = c.Owner.Creature.CombatState!.Enemies.Count(x => x.IsAlive && x.Monster?.MoveStateMachine != null);
                break;
            case WorkinGrasshopper:
                _y[6] = Grass30(original, pcs);
                _y[7] = Combo30(original);
                break;
            case LycorisBarbsOfPassion:
                _y[6] = hand.Count(x => x is MichelleKindMindreader);
                _y[7] = draw.Count(x => x is MichelleKindMindreader) + discard.Count(x => x is MichelleKindMindreader);
                break;
            case RejuvenatingResurrection:
                _y[6] = discard.Count(x => Resurrect30(x, c.IsUpgraded));
                _y[7] = discard.Count(x => Resurrect30(x, c.IsUpgraded) && x.IsUpgradable);
                break;
            case PixieMischief:
                _y[6] = discard.Count(DiscardAttackOrPowerReturnHelper.IsCandidate);
                if (c.IsSuperEvolved && OthersInHand(pcs, original) >= 2)
                    _y[7] = pcs.ExhaustPile.Cards.Count(DiscardAttackOrPowerReturnHelper.IsCandidate);
                break;
            case ChloeWhatAGal:
                _y[6] = hand.Count(x => x != original && (x.EnergyCost.GetWithModifiers(CostModifiers.Local) > 0 || x.CurrentStarCost > 0));
                break;
            case ZealotOfUnkilling:
                _y[6] = Hittable(c.Owner.Creature.CombatState!).Count(e => e.Monster?.IntendsToAttack == true);
                break;
            case SupplicantOfUnkilling:
                // This reduces HP and max HP with a floor of one. It is not
                // an attack and must never create a spurious lethal.
                _y[6] = Hittable(c.Owner.Creature.CombatState!).Sum(f => UnkillingLoss30(c, f, 1));
                _y[7] = -c.DynamicVars["StrengthPower"].IntValue;
                break;
        }
    }

    static float VisibleHealth30(CardModel? c, Creature? target, Player me, int plays)
    {
        var self = me.Creature;
        int missing = Math.Max(0, self.MaxHp - self.CurrentHp);
        int Temporary(decimal n) => AppliedPower30<TemporaryHealthPower>(self, self, n, c);
        switch (c)
        {
            case DebonairDogsitter when c.IsUpgraded && InquiringMischief.HasEnoughZeroCostCards(c):
            case SpringbloomFairy:
            case AerinCrystalianFrostward:
            case MiracleHarvest when FairyPlayedThisCombat.GetCount(me) >= 10:
            case AkinoNobleHeiress or MiyakoPuddingPoltergeist:
            case YukariHolyGuardian when Ready30(c, SkyBoundVariable.Key2):
            case Alfheimr when Ready30(c, SuperSkyBoundVariable.Key):
                return Temporary(c.DynamicVars["TemporaryHealthPower"].BaseValue) * plays;
            case IoEnchantingEducator when target != null:
                // The skill uses TotalDamage plus overkill from only the
                // first attack command of each play. The bonus strike does
                // affect the remaining enemy block and HP on a replay.
                var (pd, _, hits) = Preview(c, target);
                Preview(c, null);
                if (pd <= 0) return 0;
                int healing = 0;
                float loss = 0, block = target.Block;
                for (int r = 0; r < plays && loss < target.CurrentHp; r++)
                    for (int q = 0; q < hits && loss < target.CurrentHp; q++)
                    {
                        float per = r + q == 0 || !self.HasPower<MP.VigorPower>() ? pd
                            : SeriesDamage30(c, target, c.DynamicVars.Damage.BaseValue, true, spentVigor: true);
                        float absorbed = Math.Min(block, per);
                        float hp = Math.Max(0, Math.Min(FoeHpLoss(target, c, per, 1, block), ShellLeft(target) - loss));
                        if (q == 0) healing += Temporary((decimal)(absorbed + hp));
                        loss += hp;
                        block -= absorbed;
                    }
                return healing;
            case KokkoroFaithfulGuide when Ready30(c, SkyBoundVariable.Key2):
                return Temporary(3);
            case IllyaQueenOfNight illya when Ready30(c, SkyBoundVariable.Key2):
                return Math.Min(missing, c.DynamicVars.Heal.IntValue * (illya.IsSuperEvolved ? 2 : 1) * plays);
            case YuiFloweringHealing:
                return Math.Min(missing, c.DynamicVars.Heal.IntValue * plays);
            default: return 0;
        }
    }

    static float AutoPairBlock30(CardModel card, Player me)
    {
        if (card is not LycorisBarbsOfPassion) return 0;
        // The first auto-played partner is random. Include only its common
        // minimum block, without reading the chosen index or chaining tutors.
        float block = float.PositiveInfinity;
        foreach (var x in me.PlayerCombatState!.Hand.Cards)
        {
            if (x is not MichelleKindMindreader) continue;
            if (!MegaCrit.Sts2.Core.Hooks.Hook.ShouldPlay(me.Creature.CombatState!, x, out _, AutoPlayType.Default)) return 0;
            float value = Preview(x, null).block;
            block = Math.Min(block, Math.Max(0, CardBlockTotal(x, value, PlayCount(x, null))));
        }
        return float.IsFinite(block) ? block : 0;
    }

    static int UnkillingLoss30(CardModel c, Creature f, int plays)
    {
        return Reduction31(c.Owner.Creature, f, c, PrintedUnkilling31(c), plays).hp;
    }

    static Gain29 VisibleGains30(ShadowverseCard c, Player me, int plays)
    {
        var pcs = me.PlayerCombatState!;
        var discard = pcs.DiscardPile.Cards;
        var draw = pcs.DrawPile.Cards;
        int Cards() => c.DynamicVars.Cards.IntValue;
        switch (c)
        {
            case CitrusHereticalHermit:
                return new(0, 0, Cards() * plays - (c.IsSuperEvolved && !KeepEvolution30(c) ? plays - 1 : 0));
            case AdventOfTheEldLance:
                // The full Forestcraft pool contains common zero-cost cards.
                return new(0, 0, plays);
            case CongregantOfUnkilling:
                return new(0, 0, Congregant31(c, me, plays).cards);
            case ThicketOfGnarledHands when Accelerated31(c):
                return new(0, 0, Math.Min(plays, discard.Count(DiscardAttackOrPowerReturnHelper.IsCandidate)));
            case GladeFragrantwoodWard:
            case PrudentTanuki when Accelerated31(c):
                return new(0, Cards() * plays, 0);
            case WindFairy when Accelerated31(c):
                return new(0, 0, (1 + Cards()) * Math.Min(plays, discard.Count));
            case FillyMythmaster when c.IsSuperEvolved:
            case Yggdrasil when c.IsSuperEvolved:
            case NoscheTheriophoneDetective or GreatHartOfTheGlacialRealm:
                return new(0, 0, 2 * plays);
            case TetraLadicaForestBffs:
                // AfterCardPlayed resets the source counter before a replay.
                return new(0, 0, Products32(Boost32(c)));
            case LymagaForestChampion:
                return new(0, 0, Accelerated31(c) ? plays : !c.IsSuperEvolved ? 0 :
                    2 * (KeepEvolution30(c) ? plays : 1));
            case Briarmaiden when c.IsUpgraded:
            case CrossCombination or CynthiaChivalrousElf or GreenbrierElf
                or FairyFencer or FertileAether or KindlyExecutor or MercifulAttendant or MotherlyForestdweller
                or TitaniaQueenOfFairies or WoodlandCleaver or Woodwalkers or WoodOfBrambles:
                return new(0, 0, Cards() * plays);
            case AvatarOfFruition:
                return new(0, 0, (Cards() + (Tree31(c, c) ? 1 : 0)) * plays);
            case AriaMiasmaFairy:
                return new(0, 0, (Cards() + 1) * plays);
            case NobilisSableLilyQueen:
                return new(c.DynamicVars.Energy.IntValue * plays, 0, 2 * plays);
            case NurturingEldLance when c.IsSuperEvolved:
                return new(0, 0, (Cards() + (c.IsUpgraded ? 1 : 0)) * plays);
            case SleuthsBestFriend:
                return new(0, 0, (c.IsUpgraded && InquiringMischief.HasEnoughZeroCostCards(c) ? 2 : 1) * plays);
            case KorwaRavishingDesigner when Enhanced31(c, 3):
                return new(c.DynamicVars.Energy.IntValue * plays, 0, Cards() * plays);
            case TiaEternalCrystalian when Enhanced31(c, 1) &&
                    me.Creature.GetPower<TiaEternalCrystalianPower>()?.Shadowversebydmod_TiaEternalCrystalianAddedEveThisTurn != true:
                return new(0, 0, 1);
            case VerdiliaCastelleSisters:
                return new(0, 0, Math.Min(plays, SisterTargets31(pcs)));
            case GhastlyTreant:
                return new(0, 0, plays + Math.Clamp(Combo30(c) + plays - 3, 0, plays));
            case IntertwinedResolve or LambentCairn:
                return new(0, 0, Cards() * plays + Math.Clamp(Combo30(c) + plays - 4, 0, plays));
            case RoloRone when c.IsSuperEvolved:
            case XIIWolfraudHangedMan when Enhanced31(c, 3):
            case CastelleBuddingMage when pcs.ExhaustPile.Cards.Count >= c.DynamicVars["ExhaustThreshold"].IntValue:
            case DebonairDogsitter or FlightOfTheSwarmpetal or NoschesInterrogation or PixieParadise or UntamedTestimony:
                return new(0, 0, plays);
            case EphemeralFoxfire:
                return new(0, Cards() * ((pcs.MaxEnergy >= 4 ? plays : 0) + Math.Min(plays, Graveyard30(c) / 6)), 0);
            case AriaLadyOfTheWoods:
                return new(0, 0, MadeByAria31(c) * plays);
            case GoodFairyOfThePond:
                return new(0, 0, (Cards() + (c.IsSuperEvolved ? 1 : 0)) * plays);
            case AltheniaNurturingBloom or NatureCorroded or RufletPrimevalFairy or LeafshadowAssassin:
                return new(0, 0, Cards() * plays);
            case LilyCrystalianInnocence or SetusMaishaBladerights or WardOfUnkilling:
                return new(0, Cards() * plays, 0);
            case RainOfArrows or SproutingInitiate or BestialSwipe:
                return new(0, Cards() * Math.Clamp(Combo30(c) + plays - 3, 0, plays), 0);
            case IzudiaAnnihilationManifest when c.IsUpgraded && !shadowversebydmod.Scripts.GlobalStates.LimitedProgress.IsConsumed(c):
                return new(0, 0, 1);
            case GardenAllure:
                return new(0, Garden30(c) * plays, 0);
            case ArsMagna when c.IsUpgraded || Ready30(c, SkyBoundVariable.Key):
                return new(c.DynamicVars.Energy.IntValue * plays, 0, 0);
            case MiyakoPuddingPoltergeist when Ready30(c, SkyBoundVariable.Key2):
                return new(0, 0, 1);
            case MuimiProofOfBond when !c.IsSuperEvolved && Ready30(c, SkyBoundVariable.Key2):
                return new(0, 0, plays);
            case SheffySchneeStanz when Ready30(c, SkyBoundVariable.Key2):
                return new(0, 0, plays);
            case CagliostroGeniusAlchemist:
            case NenekaMetamorRegnant when Ready30(c, SkyBoundVariable.Key2):
            case Ranpha:
                return new(0, 0, plays);
            case MiracleHarvest:
                return new(0, FairyPlayedThisCombat.GetCount(me) >= 10 ? Cards() * plays : 0, plays);
            case FairySlugger when c.IsSuperEvolved:
                return new(0, 0, 2 * plays);
            case FloralOffering or AkinoNobleHeiress:
                return new(0, Cards() * plays, 0);
            case HarvestSeason:
                return new(0, Cards() * plays + Math.Clamp(Combo30(c) + plays - 4, 0, plays), 0);
            case KokkoroFaithfulGuide:
                return new(0, Cards() * plays + Math.Clamp(Combo30(c) + plays - 2, 0, plays), 0);
            case Alfheimr when Ready30(c, SuperSkyBoundVariable.Key):
                return new(0, Cards() * plays, 0);
            case GranAndDjeetaValiantSkyfarers when c.IsSuperEvolved:
                return new(c.DynamicVars.Energy.IntValue * plays, Cards() * plays, 0);
            case WildwoodMatriarch or ElfSong or LoveTouchFairy or BattledoreWoodsmaiden or LionelArdentElf:
                return new(0, 0, Cards() * plays);
            case DancingFairy:
                return new(c.DynamicVars.Energy.IntValue * Math.Clamp(3 - Combo30(c), 0, plays), 0, 0);
            case GuardOfTheMachinatree:
                int available = discard.Count(DiscardAttackOrPowerReturnHelper.IsCandidate);
                int other = discard.Count(x => DiscardAttackOrPowerReturnHelper.IsCandidate(x) && !Machina30(x));
                if (available == 0) return default;
                int returned = Math.Min(available, plays);
                return new(0, Math.Min(Math.Max(0, returned - other) * Cards(), draw.Count + discard.Count - returned), returned);
            case NaturesGuidance when plays > 1: // one play is covered by the base V30 handler
                int n = Math.Min(plays, discard.Count(DiscardAttackOrPowerReturnHelper.IsCandidate));
                return new(0, Math.Min(Cards() * n, draw.Count + discard.Count - n), n);
            case IrongliderElf:
                int fetch = Cards() * plays - (c.IsSuperEvolved && !KeepEvolution30(c) ? plays - 1 : 0);
                return new(0, 0, Math.Min(fetch, draw.Count(Machina30) + discard.Count(Machina30)));
            case DivineSmithing:
                return new(0, 0, GeneratedFairies30(pcs));
            case FragrantwoodWhispers:
                return new(0, c.IsSuperEvolved ? 2 * plays : 0, Cards() * plays);
            case GreatwoodWarrior when LastWordsFoundation.CanTrigger(c):
                int triggers = (Kw(c).Contains(CardKeyword.Exhaust) ? 1 : 0) + (c.IsSuperEvolved ? plays : 0);
                return new(0, 0, 2 * triggers);
            case CuriosityAbounds:
                return new(0, 0, Math.Min(Cards() * plays, draw.Count(Fetch30)));
            case Homecoming:
                return new(0, 0, plays); // optional 0..10 returns stay separate
            case WorkinGrasshopper:
                return new(0, 0, Math.Min(Grass30(c, pcs), plays * (c.IsSuperEvolved ? c.DynamicVars["SuperEvolvedCards"].IntValue : 1)));
            case LycorisBarbsOfPassion:
                return new(0, 0, Math.Min(plays, draw.Count(x => x is MichelleKindMindreader) + discard.Count(x => x is MichelleKindMindreader)));
            case PixieMischief:
                return new(0, 0, Math.Min(plays, discard.Count(DiscardAttackOrPowerReturnHelper.IsCandidate)));
            default:
                return default;
        }
    }
}
