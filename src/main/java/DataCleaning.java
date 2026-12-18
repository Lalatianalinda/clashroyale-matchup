import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.google.gson.JsonSyntaxException;
import java.io.IOException;
import java.time.Instant;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.regex.Pattern;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

/**
 * Job Hadoop de nettoyage des parties Clash Royale (une partie JSON par ligne).
 *
 * <p>Le nettoyage garantit :
 * <ul>
 *   <li>que chaque ligne est un JSON valide ;</li>
 *   <li>que chaque partie a exactement 2 joueurs, chacun avec un deck de 8 cartes ;</li>
 *   <li>l'absence de doublons exacts ;</li>
 *   <li>qu'une même partie n'est conservée qu'une fois (mêmes joueurs, même round,
 *       date identique à quelques secondes près, quel que soit l'ordre des joueurs).</li>
 * </ul>
 *
 * <p>Principe : le mapper valide chaque ligne et l'émet sous la clé
 * {@code joueur1|joueur2|round} (joueurs triés), le reducer reçoit alors toutes les
 * copies d'une même partie et ne garde que la première de chaque groupe proche dans le temps.
 */
public class DataCleaning {

    /** Compteurs Hadoop utilisés pour tracer le nettoyage dans la console et le rapport. */
    public enum CleaningCounters {
        /** Nombre de lignes lues. */
        TOTAL_LINES,
        /** Lignes qui ne sont pas un JSON valide ou dont le format est incorrect. */
        INVALID_JSON,
        /** Parties sans exactement 2 joueurs ou avec un deck qui n'a pas 8 cartes. */
        INVALID_PLAYERS_OR_DECK,
        /** Parties dont la date est absente ou illisible. */
        INVALID_DATE,
        /** Parties supprimées car déjà enregistrées. */
        DUPLICATE_REMOVED,
        /** Parties écrites en sortie. */
        VALID_MATCHES_OUTPUT
    }

    /** Séparateur utilisé dans les clés et valeurs intermédiaires. */
    private static final String SEPARATOR = "|";

    /** Nombre de joueurs attendu dans une partie. */
    private static final int PLAYERS_PER_MATCH = 2;

    /** Un deck valide = 8 cartes, chacune codée sur 2 caractères hexadécimaux. */
    private static final Pattern DECK_PATTERN = Pattern.compile("^[0-9a-fA-F]{16}$");

    /** Écart maximal (en secondes) entre deux copies d'une même partie. */
    private static final long TIME_TOLERANCE_SECONDS = 30L;

    /** Ligne rejetée, avec le compteur qui doit être incrémenté pour en garder la trace. */
    private static class InvalidRecordException extends Exception {
        private final CleaningCounters reason;

        InvalidRecordException(CleaningCounters reason) {
            super(reason.name());
            this.reason = reason;
        }

        CleaningCounters getReason() {
            return reason;
        }
    }

    /**
     * Partie associée à son horodatage, transmise du mapper au reducer
     * sous la forme texte {@code timestamp|json}.
     */
    private static final class MatchRecord {
        final long timestamp;
        final String json;

        private MatchRecord(long timestamp, String json) {
            this.timestamp = timestamp;
            this.json = json;
        }

        /** Encode une partie au format {@code timestamp|json}. */
        static String encode(long timestamp, String json) {
            return timestamp + SEPARATOR + json;
        }

        /** Décode une valeur produite par {@link #encode(long, String)}. */
        static MatchRecord decode(String raw) {
            int separatorIndex = raw.indexOf(SEPARATOR);
            long timestamp = Long.parseLong(raw.substring(0, separatorIndex));
            return new MatchRecord(timestamp, raw.substring(separatorIndex + 1));
        }

        /**
         * Indique si cette partie est un doublon de {@code earlier}
         * (les deux appartenant au même groupe joueurs/round).
         *
         * @param earlier partie conservée, d'horodatage inférieur ou égal
         */
        boolean isDuplicateOf(MatchRecord earlier) {
            return timestamp - earlier.timestamp <= TIME_TOLERANCE_SECONDS;
        }
    }

    /** Valide chaque ligne et l'émet sous une clé identique pour toutes les copies d'une partie. */
    public static class CleaningMapper extends Mapper<Object, Text, Text, Text> {
        private final Text outKey = new Text();
        private final Text outValue = new Text();

        /** Émet {@code (joueur1|joueur2|round, timestamp|json)} ou comptabilise la ligne rejetée. */
        @Override
        protected void map(Object key, Text value, Context context) throws IOException, InterruptedException {
            context.getCounter(CleaningCounters.TOTAL_LINES).increment(1);
            String line = value.toString().trim();
            try {
                JsonObject match = parseJsonObject(line);
                outKey.set(buildMatchKey(match));
                outValue.set(MatchRecord.encode(parseEpochSeconds(match), line));
                context.write(outKey, outValue);
            } catch (InvalidRecordException e) {
                context.getCounter(e.getReason()).increment(1);
            }
        }

        /** Parse la ligne en objet JSON, ou rejette la ligne (vide, syntaxe invalide, pas un objet). */
        private static JsonObject parseJsonObject(String line) throws InvalidRecordException {
            try {
                return JsonParser.parseString(line).getAsJsonObject();
            } catch (JsonSyntaxException | IllegalStateException e) {
                throw new InvalidRecordException(CleaningCounters.INVALID_JSON);
            }
        }

        /**
         * Construit la clé {@code joueur1|joueur2|round}. Les joueurs sont triés pour que
         * la clé soit la même que la partie ait été téléchargée depuis le joueur A ou B.
         */
        private static String buildMatchKey(JsonObject match) throws InvalidRecordException {
            List<String> keyParts = extractSortedPlayerTags(match);
            keyParts.add(readString(match, "round", CleaningCounters.INVALID_JSON));
            return String.join(SEPARATOR, keyParts);
        }

        /** Retourne les tags des deux joueurs triés, après validation de leurs decks. */
        private static List<String> extractSortedPlayerTags(JsonObject match) throws InvalidRecordException {
            List<String> tags = new ArrayList<>();
            for (JsonObject player : extractPlayers(match)) {
                requireValidDeck(player);
                tags.add(readString(player, "utag", CleaningCounters.INVALID_PLAYERS_OR_DECK));
            }
            Collections.sort(tags);
            return tags;
        }

        /** Retourne les joueurs de la partie, ou rejette la ligne s'il n'y en a pas exactement deux. */
        private static List<JsonObject> extractPlayers(JsonObject match) throws InvalidRecordException {
            JsonElement element = match.get("players");
            if (element == null || !element.isJsonArray()
                    || element.getAsJsonArray().size() != PLAYERS_PER_MATCH) {
                throw new InvalidRecordException(CleaningCounters.INVALID_PLAYERS_OR_DECK);
            }
            List<JsonObject> players = new ArrayList<>();
            for (JsonElement player : element.getAsJsonArray()) {
                if (!player.isJsonObject()) {
                    throw new InvalidRecordException(CleaningCounters.INVALID_PLAYERS_OR_DECK);
                }
                players.add(player.getAsJsonObject());
            }
            return players;
        }

        /** Rejette la ligne si le deck du joueur ne comporte pas exactement 8 cartes. */
        private static void requireValidDeck(JsonObject player) throws InvalidRecordException {
            String deck = readString(player, "deck", CleaningCounters.INVALID_PLAYERS_OR_DECK);
            if (!DECK_PATTERN.matcher(deck).matches()) {
                throw new InvalidRecordException(CleaningCounters.INVALID_PLAYERS_OR_DECK);
            }
        }

        /** Convertit le champ {@code date} (format ISO-8601) en timestamp Unix, en secondes. */
        private static long parseEpochSeconds(JsonObject match) throws InvalidRecordException {
            String date = readString(match, "date", CleaningCounters.INVALID_DATE);
            try {
                return Instant.parse(date).getEpochSecond();
            } catch (DateTimeParseException e) {
                throw new InvalidRecordException(CleaningCounters.INVALID_DATE);
            }
        }

        /**
         * Lit un champ de type simple (texte ou nombre).
         *
         * @param reason compteur à incrémenter si le champ est absent, null ou n'est pas un type simple
         */
        private static String readString(JsonObject object, String field, CleaningCounters reason)
                throws InvalidRecordException {
            JsonElement element = object.get(field);
            if (element == null || !element.isJsonPrimitive()) {
                throw new InvalidRecordException(reason);
            }
            return element.getAsString();
        }
    }

    /** Supprime, pour chaque groupe joueurs/round, les copies d'une même partie. */
    public static class CleaningReducer extends Reducer<Text, Text, NullWritable, Text> {
        private final Text outValue = new Text();

        /**
         * Parcourt les parties du groupe par ordre chronologique et n'écrit que celles qui
         * ne sont pas des doublons d'une partie déjà conservée.
         *
         * <p>La comparaison se fait avec la dernière partie <em>conservée</em> (et non la précédente)
         * pour que des écarts successifs de quelques secondes ne fassent pas dériver la fenêtre.
         */
        @Override
        protected void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {
            MatchRecord lastKept = null;
            for (MatchRecord record : readSortedRecords(values)) {
                if (lastKept != null && record.isDuplicateOf(lastKept)) {
                    context.getCounter(CleaningCounters.DUPLICATE_REMOVED).increment(1);
                } else {
                    outValue.set(record.json);
                    context.write(NullWritable.get(), outValue);
                    context.getCounter(CleaningCounters.VALID_MATCHES_OUTPUT).increment(1);
                    lastKept = record;
                }
            }
        }

        /** Décode les valeurs reçues et les trie par horodatage croissant. */
        private static List<MatchRecord> readSortedRecords(Iterable<Text> values) {
            List<MatchRecord> records = new ArrayList<>();
            for (Text value : values) {
                records.add(MatchRecord.decode(value.toString()));
            }
            records.sort(Comparator.comparingLong(record -> record.timestamp));
            return records;
        }
    }

    /** Point d'entrée : {@code DataCleaning <chemin d'entrée> <chemin de sortie>}. */
    public static void main(String[] args)
            throws IOException, InterruptedException, ClassNotFoundException {
        if (args.length != 2) {
            System.err.println("Usage: DataCleaning <input path> <output path>");
            System.exit(-1);
        }
        Job job = createJob(args[0], args[1]);
        System.exit(job.waitForCompletion(true) ? 0 : 1);
    }

    /** Configure le job : classes mapper/reducer, types de clés/valeurs et chemins HDFS. */
    private static Job createJob(String inputPath, String outputPath) throws IOException {
        Job job = Job.getInstance(new Configuration(), "Clash Royale Data Cleaning");
        job.setJarByClass(DataCleaning.class);

        job.setMapperClass(CleaningMapper.class);
        job.setReducerClass(CleaningReducer.class);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(Text.class);

        job.setOutputKeyClass(NullWritable.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(inputPath));
        FileOutputFormat.setOutputPath(job, new Path(outputPath));
        return job;
    }
}